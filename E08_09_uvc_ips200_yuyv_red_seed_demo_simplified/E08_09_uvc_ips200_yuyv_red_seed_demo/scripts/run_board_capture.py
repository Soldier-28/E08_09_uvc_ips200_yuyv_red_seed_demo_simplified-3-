#!/usr/bin/env python3
import argparse
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path


def build_remote_command(remote_dir: str, program: str, program_args: list[str]) -> str:
    """构造板端执行命令。

    功能：
    1. 进入指定目录并确保目标程序具备可执行权限。
    2. 启动程序、打印远端 PID，并保持 SSH 会话持续转发标准输出。
    """
    argv = " ".join(shlex.quote(arg) for arg in [f"./{program}", *program_args])
    return (
        "sh -lc "
        + shlex.quote(
            f"cd {shlex.quote(remote_dir)} && "
            f"chmod +x {shlex.quote(program)} && "
            f"{argv} 2>&1 & "
            "pid=$!; "
            'echo "__REMOTE_PID__:${pid}"; '
            "wait ${pid}"
        )
    )


def send_signal(board_ip: str, program: str, remote_pid: int | None, sig_name: str) -> None:
    """向板端程序发送终止信号。

    说明：
    1. 先尝试按进程名发送信号，再在已知 PID 时额外补一条定点信号。
    2. 失败不会抛异常，便于清理阶段尽量继续推进。
    """
    remote_actions = [f"killall -{sig_name} {shlex.quote(program)} >/dev/null 2>&1 || true"]
    if remote_pid is not None:
        remote_actions.append(f"kill -{sig_name} {remote_pid} >/dev/null 2>&1 || true")
    subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            f"root@{board_ip}",
            "sh -lc " + shlex.quote("; ".join(remote_actions)),
        ],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def main() -> int:
    """采集板端连续性能样本并保存原始日志。

    说明：
    1. 通过 SSH 启动板端程序，实时转发输出并统计 `ok_fps=` 样本行数。
    2. 达到目标样本数后先发 INT，再在超时后升级为 TERM，最后校验采样数量。
    """
    parser = argparse.ArgumentParser(description="Capture consecutive perf samples from the board.")
    parser.add_argument("--board-ip", required=True)
    parser.add_argument("--viewer-ip", required=True)
    parser.add_argument("--viewer-port", type=int, default=19090)
    parser.add_argument("--program", default="E08_09_uvc_ips200_yuyv_red_seed_demo")
    parser.add_argument("--remote-dir", default="/home/root")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help="Extra runtime args appended after the required viewer args.",
    )
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    program_args = [
        "--viewer-ip",
        args.viewer_ip,
        "--viewer-port",
        str(args.viewer_port),
        *args.extra_arg,
    ]
    remote_command = build_remote_command(args.remote_dir, args.program, program_args)
    ssh_command = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ServerAliveInterval=5",
        "-o",
        "ServerAliveCountMax=24",
        f"root@{args.board_ip}",
        remote_command,
    ]

    remote_pid: int | None = None
    sample_count = 0
    stop_sent = False

    process = subprocess.Popen(
        ssh_command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    stop_deadline: float | None = None

    def cleanup(sig_name: str, force: bool = False) -> None:
        """按当前清理阶段向远端发送停止信号并记录截止时间。"""
        nonlocal stop_sent
        nonlocal stop_deadline
        if force or not stop_sent:
            send_signal(args.board_ip, args.program, remote_pid, sig_name)
            if not force:
                stop_sent = True
                stop_deadline = time.monotonic() + 8.0

    def handle_signal(signum, _frame) -> None:
        """处理本地中断信号，尽量把远端采集进程一并停掉。"""
        cleanup("INT")
        process.terminate()
        raise SystemExit(130 if signum == signal.SIGINT else 143)

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    with output_path.open("w", encoding="utf-8") as fp:
        assert process.stdout is not None
        for line in process.stdout:
            fp.write(line)
            fp.flush()
            sys.stdout.write(line)
            sys.stdout.flush()

            stripped = line.strip()
            if stripped.startswith("__REMOTE_PID__:"):
                try:
                    remote_pid = int(stripped.split(":", 1)[1])
                except ValueError:
                    remote_pid = None
                continue

            if stripped.startswith("ok_fps="):
                sample_count += 1
                if sample_count >= args.samples and not stop_sent:
                    cleanup("INT")

            if stop_sent and stop_deadline is not None and time.monotonic() > stop_deadline:
                cleanup("TERM", force=True)
                process.terminate()
                break

    return_code = process.wait()
    if sample_count < args.samples:
        print(
            f"ERROR: only captured {sample_count} perf samples, expected {args.samples}.",
            file=sys.stderr,
        )
        return 1
    if return_code not in (0, 255):
        print(f"ERROR: ssh session exited with code {return_code}.", file=sys.stderr)
        return return_code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
