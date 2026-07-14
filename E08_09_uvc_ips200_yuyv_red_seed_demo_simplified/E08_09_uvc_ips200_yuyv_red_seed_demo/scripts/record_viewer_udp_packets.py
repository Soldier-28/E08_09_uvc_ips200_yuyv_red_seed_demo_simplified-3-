#!/usr/bin/env python3
"""Record every relayed E08 viewer UDP datagram to disk.

The recorder intentionally does not parse, sample, compress, or drop packets in
user space. It stores each UDP datagram with arrival time and peer information
so later analysis can replay the exact stream that reached the Ubuntu VM.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import queue
import re
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit


DEFAULT_OUTPUT_ROOT = Path("/home/seekfree/LS2K0300_Library/LS2K300_Library/auto_saved_viewer_packets")
CAPTURE_MAGIC = b"LSFVCAP1\n"
RECORD_HEADER = struct.Struct("<QHHI")
SESSION_RE = re.compile(r"^capture_(\d{6})_")
DEFAULT_CONTROL_HTTP_PORT = 29100
CONTROL_SERVER_PID_FILE = "control_server.pid"
CONTROL_SERVER_INFO_FILE = "control_server_info.json"
MIN_HEALTHY_RECV_BUFFER = 8 * 1024 * 1024
UDP_GAP_THRESHOLDS_NS = {
    "over_20ms": 20_000_000,
    "over_50ms": 50_000_000,
    "over_100ms": 100_000_000,
}


class StopRequested(Exception):
    pass


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def process_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def process_is_zombie(pid: int) -> bool:
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    parts = stat_text.split()
    return len(parts) > 2 and parts[2] == "Z"


def process_matches_recorder(pid: int) -> bool:
    cmdline_path = Path(f"/proc/{pid}/cmdline")
    try:
        cmdline = cmdline_path.read_bytes().decode("utf-8", errors="ignore").replace("\0", " ")
    except OSError:
        return False
    return "record_viewer_udp_packets.py" in cmdline


def current_recorder_pid(output_root: Path) -> int | None:
    pid_path = output_root / "current_recorder.pid"
    for candidate in (pid_path,):
        try:
            if candidate.exists():
                return int(candidate.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            with contextlib.suppress(OSError):
                candidate.unlink(missing_ok=True)

    current_capture = output_root / "current_capture.txt"
    try:
        if current_capture.exists():
            capture_dir = Path(current_capture.read_text(encoding="utf-8").strip())
            manifest = load_json_file(capture_dir / "manifest.json") or {}
            if manifest.get("status") not in ("running", None):
                return None
            capture_pid = capture_dir / "recorder.pid"
            if capture_pid.exists():
                return int(capture_pid.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    return None


def load_json_file(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def read_int_file(path: str) -> int | None:
    try:
        return int(Path(path).read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def system_udp_buffer_limits() -> dict[str, int | None]:
    return {
        "net.core.rmem_max": read_int_file("/proc/sys/net/core/rmem_max"),
        "net.core.rmem_default": read_int_file("/proc/sys/net/core/rmem_default"),
        "net.core.wmem_max": read_int_file("/proc/sys/net/core/wmem_max"),
        "net.core.wmem_default": read_int_file("/proc/sys/net/core/wmem_default"),
    }


def udp_buffer_health(requested: int, actual: int) -> dict[str, Any]:
    ok = actual >= min(requested, MIN_HEALTHY_RECV_BUFFER)
    warning = ""
    if not ok:
        warning = (
            "VM UDP receive buffer is too small for E08 viewer captures. "
            "Run: sudo sysctl -w net.core.rmem_max=67108864 "
            "net.core.rmem_default=67108864 net.core.wmem_max=67108864 "
            "net.core.wmem_default=67108864"
        )
    return {
        "ok": ok,
        "min_healthy_socket_recv_buffer": MIN_HEALTHY_RECV_BUFFER,
        "requested_socket_recv_buffer": requested,
        "actual_socket_recv_buffer": actual,
        "warning": warning,
        "system_udp_buffer_limits": system_udp_buffer_limits(),
    }


def latest_capture_dir(output_root: Path) -> Path | None:
    for name in ("current_capture.txt", "latest_capture.txt"):
        pointer = output_root / name
        try:
            if pointer.exists():
                capture_dir = Path(pointer.read_text(encoding="utf-8").strip())
                if capture_dir.exists():
                    return capture_dir
        except OSError:
            pass

    latest: Path | None = None
    try:
        for child in output_root.iterdir():
            if child.is_dir() and SESSION_RE.match(child.name):
                if latest is None or child.name > latest.name:
                    latest = child
    except OSError:
        return None
    return latest


def packet_capture_summary(capture_dir: Path | None, *, ok: bool = True, status: str = "", error: str = "") -> dict[str, Any]:
    if capture_dir is None:
        return {
            "ok": ok,
            "status": status or "not_running",
            "capture_dir": "",
            "packet_file": "",
            "manifest_file": "",
            "packets": 0,
            "bytes": 0,
            "error": error,
        }

    manifest_file = capture_dir / "manifest.json"
    manifest = load_json_file(manifest_file) or {}
    packet_file = Path(str(manifest.get("packet_file") or capture_dir / "packets.lsfvudp"))
    return {
        "ok": ok,
        "status": str(manifest.get("status") or status or ""),
        "capture_dir": str(capture_dir),
        "packet_file": str(packet_file),
        "manifest_file": str(manifest_file),
        "packets": int(manifest.get("packets") or 0),
        "bytes": int(manifest.get("bytes") or 0),
        "started_at": str(manifest.get("started_at") or ""),
        "stopped_at": str(manifest.get("stopped_at") or ""),
        "duration_seconds": manifest.get("duration_seconds", ""),
        "error": error or str(manifest.get("error") or ""),
    }


def wait_for_ready_file(path: Path, timeout_s: float) -> str:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            text = path.read_text(encoding="utf-8").strip()
        except OSError:
            text = ""
        if text:
            return text
        time.sleep(0.05)
    raise TimeoutError(f"recorder did not report ready within {timeout_s:.1f}s")


def start_recorder_subprocess(args: argparse.Namespace, output_root: Path, replace: bool) -> dict[str, Any]:
    if replace:
        stop_current(output_root)

    output_root.mkdir(parents=True, exist_ok=True)
    fd, ready_name = tempfile.mkstemp(prefix="viewer_capture_ready_", suffix=".txt", dir=str(output_root))
    os.close(fd)
    ready_file = Path(ready_name)
    ready_file.unlink(missing_ok=True)
    script_path = Path(__file__).resolve()
    script_cwd = script_path.parent.parent

    cmd = [
        sys.executable,
        str(script_path),
        "--bind-ip",
        args.bind_ip,
        "--bind-port",
        str(args.bind_port),
        "--output-root",
        str(output_root),
        "--project-name",
        args.project_name,
        "--recv-buffer",
        str(args.recv_buffer),
        "--manifest-interval-packets",
        str(args.manifest_interval_packets),
        "--manifest-interval-seconds",
        str(args.manifest_interval_seconds),
        "--ready-file",
        str(ready_file),
    ]
    if not replace:
        pid = current_recorder_pid(output_root)
        if pid is not None and process_exists(pid):
            capture_dir = latest_capture_dir(output_root)
            summary = packet_capture_summary(capture_dir, status="running")
            summary["already_running"] = True
            return summary

    log_path = output_root / "control_server_child.log"
    with log_path.open("ab", buffering=0) as log_fp:
        subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log_fp,
            stderr=log_fp,
            start_new_session=True,
            close_fds=True,
            cwd=str(script_cwd),
        )

    ready_text = wait_for_ready_file(ready_file, args.control_ready_timeout)
    ready_file.unlink(missing_ok=True)
    if ready_text.startswith("ERROR:"):
        raise RuntimeError(ready_text)
    capture_dir = Path(ready_text)
    return packet_capture_summary(capture_dir, status="running")


def stop_recorder_for_control(output_root: Path, timeout_s: float) -> dict[str, Any]:
    before_capture = latest_capture_dir(output_root)
    result = stop_current(output_root, timeout_s)
    capture_dir = before_capture or latest_capture_dir(output_root)
    if result not in (0,):
        summary = packet_capture_summary(capture_dir, ok=False, error=f"stop_current returned {result}")
        summary["status"] = summary.get("status") or "error"
        return summary

    deadline = time.monotonic() + max(0.2, timeout_s)
    while time.monotonic() < deadline:
        summary = packet_capture_summary(capture_dir or latest_capture_dir(output_root), status="stopped")
        if summary.get("status") != "running":
            return summary
        time.sleep(0.05)
    return packet_capture_summary(capture_dir or latest_capture_dir(output_root), status="stopped")


class PacketCaptureControlServer:
    def __init__(self, args: argparse.Namespace, output_root: Path) -> None:
        self.args = args
        self.output_root = output_root

    def start(self, replace: bool) -> dict[str, Any]:
        return start_recorder_subprocess(self.args, self.output_root, replace)

    def stop(self) -> dict[str, Any]:
        return stop_recorder_for_control(self.output_root, self.args.control_stop_timeout)

    def status(self) -> dict[str, Any]:
        summary = packet_capture_summary(latest_capture_dir(self.output_root))
        pid = current_recorder_pid(self.output_root)
        running = bool(pid is not None and process_exists(pid) and process_matches_recorder(pid))
        summary["recorder_pid"] = pid or 0
        summary["running"] = running
        summary["control_pid"] = os.getpid()
        summary["control_script"] = str(Path(__file__).resolve())
        summary["control_cwd"] = os.getcwd()
        summary["control_output_root"] = str(self.output_root)
        if running and summary.get("status") != "running":
            summary["status"] = "running"
        if not running and summary.get("status") == "running":
            summary["status"] = "stale"
            summary["error"] = summary.get("error") or "latest manifest is running but recorder process is gone"
        return summary


def make_control_handler(controller: PacketCaptureControlServer):
    class ControlHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if path in ("/", "/packet_capture/status"):
                self._send_json(controller.status())
                return
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

        def do_POST(self) -> None:
            path = urlsplit(self.path).path
            try:
                if path == "/packet_capture/start":
                    query = parse_qs(urlsplit(self.path).query)
                    replace = (query.get("replace", ["0"])[0] or "0").lower() in ("1", "true", "yes", "on")
                    self._send_json(controller.start(replace=replace))
                    return
                if path == "/packet_capture/stop":
                    self._send_json(controller.stop())
                    return
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    return ControlHandler


def run_control_server(args: argparse.Namespace, output_root: Path) -> int:
    controller = PacketCaptureControlServer(args, output_root)
    handler = make_control_handler(controller)
    server = ThreadingHTTPServer((args.http_bind, args.http_port), handler)
    output_root.mkdir(parents=True, exist_ok=True)
    pid_file = output_root / CONTROL_SERVER_PID_FILE
    info_file = output_root / CONTROL_SERVER_INFO_FILE
    atomic_write_text(pid_file, f"{os.getpid()}\n")
    atomic_write_text(
        info_file,
        json.dumps(
            {
                "pid": os.getpid(),
                "script": str(Path(__file__).resolve()),
                "cwd": os.getcwd(),
                "http_bind": args.http_bind,
                "http_port": args.http_port,
                "udp_bind": args.bind_ip,
                "udp_port": args.bind_port,
                "output_root": str(output_root),
                "started_at": now_iso(),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
    )
    print(
        f"Packet capture control ready: http://{args.http_bind}:{args.http_port} "
        f"-> UDP {args.bind_ip}:{args.bind_port}, output {output_root}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        try:
            if pid_file.exists() and pid_file.read_text(encoding="utf-8").strip() == str(os.getpid()):
                pid_file.unlink()
        except Exception:
            pass
    return 0


def stop_current(output_root: Path, timeout_s: float = 3.0) -> int:
    pid_path = output_root / "current_recorder.pid"
    pid = current_recorder_pid(output_root)
    if pid is None:
        print("No current recorder pid file.", file=sys.stderr)
        return 0

    if not process_exists(pid) or process_is_zombie(pid):
        pid_path.unlink(missing_ok=True)
        print(f"Recorder pid {pid} is not running.", file=sys.stderr)
        return 0

    if not process_matches_recorder(pid):
        print(f"Refusing to stop pid {pid}: it does not look like record_viewer_udp_packets.py.", file=sys.stderr)
        return 2

    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not process_exists(pid) or process_is_zombie(pid):
            pid_path.unlink(missing_ok=True)
            print(f"Stopped previous recorder pid {pid}.", file=sys.stderr)
            return 0
        time.sleep(0.1)

    print(f"Previous recorder pid {pid} did not exit within {timeout_s:.1f}s.", file=sys.stderr)
    return 1


def next_capture_dir(output_root: Path) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    max_seq = 0
    for child in output_root.iterdir():
        if not child.is_dir():
            continue
        match = SESSION_RE.match(child.name)
        if match:
            max_seq = max(max_seq, int(match.group(1)))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for seq in range(max_seq + 1, max_seq + 1000):
        candidate = output_root / f"capture_{seq:06d}_{timestamp}"
        try:
            candidate.mkdir(parents=False, exist_ok=False)
            return candidate
        except FileExistsError:
            continue
    raise RuntimeError("failed to allocate a unique capture directory")


def write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    offset = 0
    while offset < len(view):
        written = os.write(fd, view[offset:])
        if written <= 0:
            raise OSError("short write while recording UDP packet")
        offset += written


def build_manifest(
    *,
    args: argparse.Namespace,
    capture_dir: Path,
    packet_file: Path,
    socket_recv_buffer: int,
    started_at_ns: int,
    stopped_at_ns: int | None,
    packets: int,
    bytes_received: int,
    peers: dict[str, int],
    status: str,
    max_inter_packet_gap_ns: int = 0,
    inter_packet_gap_counts: dict[str, int] | None = None,
    writer_queue_peak: int = 0,
    error: str | None = None,
) -> dict[str, Any]:
    inter_packet_gap_counts = inter_packet_gap_counts or {}
    recv_buffer_health = udp_buffer_health(args.recv_buffer, socket_recv_buffer)
    manifest: dict[str, Any] = {
        "format": {
            "name": "LSFVCAP1",
            "magic": CAPTURE_MAGIC.decode("ascii"),
            "record_header": "<QHHI",
            "record_fields": [
                "timestamp_ns",
                "peer_ip_len",
                "peer_port",
                "packet_len",
                "peer_ip_utf8",
                "packet_bytes",
            ],
            "packet_bytes_note": "Each packet_bytes field is the UDP datagram exactly as received by recvfrom().",
        },
        "project_name": args.project_name,
        "capture_dir": str(capture_dir),
        "packet_file": str(packet_file),
        "bind_ip": args.bind_ip,
        "bind_port": args.bind_port,
        "requested_socket_recv_buffer": args.recv_buffer,
        "actual_socket_recv_buffer": socket_recv_buffer,
        "socket_recv_buffer_health": recv_buffer_health,
        "started_at": datetime.fromtimestamp(started_at_ns / 1_000_000_000).astimezone().isoformat(timespec="seconds"),
        "started_at_ns": started_at_ns,
        "stopped_at": None,
        "stopped_at_ns": None,
        "status": status,
        "pid": os.getpid(),
        "packets": packets,
        "bytes": bytes_received,
        "peers": peers,
        "max_inter_packet_gap_ms": round(max_inter_packet_gap_ns / 1_000_000, 3),
        "inter_packet_gap_counts": dict(inter_packet_gap_counts),
        "writer_queue_peak": writer_queue_peak,
        "notes": [
            "The recorder stores every UDP datagram received by the VM-side socket.",
            "UDP loss before recvfrom(), for example NIC/kernel buffer overflow, cannot be reconstructed later.",
            "UDP packets are queued in memory before disk writes so short disk stalls do not block recvfrom().",
            "Use parse_saved_viewer_packets.py on packets.lsfvudp for frame and metadata analysis.",
        ],
    }
    if stopped_at_ns is not None:
        manifest["stopped_at"] = datetime.fromtimestamp(stopped_at_ns / 1_000_000_000).astimezone().isoformat(timespec="seconds")
        manifest["stopped_at_ns"] = stopped_at_ns
        duration_seconds = max(0, stopped_at_ns - started_at_ns) / 1_000_000_000
        manifest["duration_seconds"] = round(duration_seconds, 3)
        if duration_seconds > 0:
            manifest["packets_per_second"] = round(packets / duration_seconds, 1)
            manifest["megabytes_per_second"] = round(bytes_received / duration_seconds / 1024 / 1024, 3)
    if error:
        manifest["error"] = error
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record all E08 viewer UDP packets forwarded to this Ubuntu VM.")
    parser.add_argument("--bind-ip", default="0.0.0.0", help="UDP bind IP. Default: 0.0.0.0")
    parser.add_argument("--bind-port", type=int, default=19100, help="UDP bind port. Default: 19100")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT, help=f"Capture root. Default: {DEFAULT_OUTPUT_ROOT}")
    parser.add_argument("--project-name", default="E08_09_uvc_ips200_yuyv_red_seed_demo")
    parser.add_argument("--recv-buffer", type=int, default=64 * 1024 * 1024, help="Requested SO_RCVBUF bytes.")
    parser.add_argument("--ready-file", type=Path, default=None, help="Write the capture directory path here after bind succeeds.")
    parser.add_argument("--replace-current", action="store_true", help="Stop the current recorder from this output root before starting.")
    parser.add_argument("--stop-current", action="store_true", help="Stop the current recorder from this output root and exit.")
    parser.add_argument("--control-server", action="store_true", help="Run a small HTTP server that starts/stops the VM-side UDP recorder.")
    parser.add_argument("--http-bind", default="0.0.0.0", help="HTTP bind IP for --control-server. Default: 0.0.0.0")
    parser.add_argument("--http-port", type=int, default=DEFAULT_CONTROL_HTTP_PORT, help=f"HTTP port for --control-server. Default: {DEFAULT_CONTROL_HTTP_PORT}")
    parser.add_argument("--control-ready-timeout", type=float, default=4.0)
    parser.add_argument("--control-stop-timeout", type=float, default=4.0)
    parser.add_argument("--manifest-interval-packets", type=int, default=1000)
    parser.add_argument("--manifest-interval-seconds", type=float, default=5.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_root = args.output_root.expanduser().resolve()

    if args.control_server:
        return run_control_server(args, output_root)
    if args.stop_current:
        return stop_current(output_root)
    if args.replace_current:
        stop_result = stop_current(output_root)
        if stop_result not in (0,):
            return stop_result

    capture_dir = next_capture_dir(output_root)
    packet_file = capture_dir / "packets.lsfvudp"
    manifest_file = capture_dir / "manifest.json"
    log_file = capture_dir / "recorder.log"
    capture_pid_file = capture_dir / "recorder.pid"
    current_pid_file = output_root / "current_recorder.pid"

    stop_requested = False

    def request_stop(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    def log(message: str) -> None:
        line = f"[{now_iso()}] {message}"
        with log_file.open("a", encoding="utf-8") as fp:
            fp.write(line + "\n")
        print(line, flush=True)

    fd = -1
    sock: socket.socket | None = None
    packets = 0
    bytes_received = 0
    peers: dict[str, int] = {}
    started_at_ns = time.time_ns()
    stopped_at_ns: int | None = None
    status = "running"
    error: str | None = None
    actual_recv_buffer = 0
    last_packet_ns: int | None = None
    max_inter_packet_gap_ns = 0
    inter_packet_gap_counts = {name: 0 for name in UDP_GAP_THRESHOLDS_NS}
    writer_queue_peak = 0
    writer_queue: queue.Queue[bytes | None] = queue.Queue()
    writer_errors: list[BaseException] = []

    def writer_main() -> None:
        while True:
            item = writer_queue.get()
            try:
                if item is None:
                    return
                write_all(fd, item)
            except BaseException as exc:
                writer_errors.append(exc)
                return
            finally:
                writer_queue.task_done()

    try:
        fd = os.open(packet_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        write_all(fd, CAPTURE_MAGIC)
        writer_thread = threading.Thread(target=writer_main, name="viewer-packet-writer", daemon=False)
        writer_thread.start()

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, args.recv_buffer)
        actual_recv_buffer = int(sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF))
        sock.bind((args.bind_ip, args.bind_port))
        sock.settimeout(1.0)

        atomic_write_text(capture_pid_file, f"{os.getpid()}\n")
        atomic_write_text(current_pid_file, f"{os.getpid()}\n")
        atomic_write_text(output_root / "latest_capture.txt", str(capture_dir) + "\n")
        atomic_write_text(output_root / "current_capture.txt", str(capture_dir) + "\n")
        if args.ready_file is not None:
            atomic_write_text(args.ready_file, str(capture_dir) + "\n")

        manifest = build_manifest(
            args=args,
            capture_dir=capture_dir,
            packet_file=packet_file,
            socket_recv_buffer=actual_recv_buffer,
            started_at_ns=started_at_ns,
            stopped_at_ns=None,
            packets=packets,
            bytes_received=bytes_received,
            peers=peers,
            status=status,
            max_inter_packet_gap_ns=max_inter_packet_gap_ns,
            inter_packet_gap_counts=inter_packet_gap_counts,
            writer_queue_peak=writer_queue_peak,
        )
        atomic_write_text(manifest_file, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

        log(f"recording UDP {args.bind_ip}:{args.bind_port} -> {packet_file}")
        log(f"capture_dir={capture_dir}")
        log(f"SO_RCVBUF requested={args.recv_buffer} actual={actual_recv_buffer}")
        if not udp_buffer_health(args.recv_buffer, actual_recv_buffer)["ok"]:
            log("WARNING: UDP receive buffer is below the healthy threshold; VM-side capture can drop chunks under bursty traffic.")

        last_manifest_packets = 0
        last_manifest_time = time.monotonic()

        while not stop_requested:
            try:
                packet, addr = sock.recvfrom(65535)
            except socket.timeout:
                pass
            except OSError as exc:
                if stop_requested:
                    break
                raise exc
            else:
                if writer_errors:
                    raise writer_errors[0]

                timestamp_ns = time.time_ns()
                if last_packet_ns is not None:
                    gap_ns = max(0, timestamp_ns - last_packet_ns)
                    max_inter_packet_gap_ns = max(max_inter_packet_gap_ns, gap_ns)
                    for name, threshold_ns in UDP_GAP_THRESHOLDS_NS.items():
                        if gap_ns > threshold_ns:
                            inter_packet_gap_counts[name] += 1
                last_packet_ns = timestamp_ns

                peer_ip = str(addr[0]).encode("utf-8")
                peer_port = int(addr[1])
                record = RECORD_HEADER.pack(timestamp_ns, len(peer_ip), peer_port, len(packet)) + peer_ip + packet
                writer_queue.put(record)
                writer_queue_peak = max(writer_queue_peak, writer_queue.qsize())

                packets += 1
                bytes_received += len(packet)
                peer_key = f"{addr[0]}:{addr[1]}"
                peers[peer_key] = peers.get(peer_key, 0) + 1

            now_mono = time.monotonic()
            if (
                packets - last_manifest_packets >= args.manifest_interval_packets
                or now_mono - last_manifest_time >= args.manifest_interval_seconds
            ):
                manifest = build_manifest(
                    args=args,
                    capture_dir=capture_dir,
                    packet_file=packet_file,
                    socket_recv_buffer=actual_recv_buffer,
                    started_at_ns=started_at_ns,
                    stopped_at_ns=None,
                    packets=packets,
                    bytes_received=bytes_received,
                    peers=peers,
                    status=status,
                    max_inter_packet_gap_ns=max_inter_packet_gap_ns,
                    inter_packet_gap_counts=inter_packet_gap_counts,
                    writer_queue_peak=writer_queue_peak,
                )
                atomic_write_text(manifest_file, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
                last_manifest_packets = packets
                last_manifest_time = now_mono

        status = "stopped"
        stopped_at_ns = time.time_ns()
        writer_queue.put(None)
        writer_queue.join()
        writer_thread.join(timeout=5.0)
        if writer_errors:
            raise writer_errors[0]
        log(f"stopped packets={packets} bytes={bytes_received}")
        return 0
    except Exception as exc:
        status = "error"
        error = str(exc)
        stopped_at_ns = time.time_ns()
        try:
            log(f"ERROR: {exc}")
        except Exception:
            print(f"ERROR: {exc}", file=sys.stderr)
        if args.ready_file is not None:
            try:
                atomic_write_text(args.ready_file, f"ERROR: {exc}\n")
            except Exception:
                pass
        return 1
    finally:
        if sock is not None:
            sock.close()
        if "writer_thread" in locals() and writer_thread.is_alive():
            writer_queue.put(None)
            writer_thread.join(timeout=5.0)
        if fd >= 0:
            os.close(fd)
        stopped_at_ns = stopped_at_ns or time.time_ns()
        manifest = build_manifest(
            args=args,
            capture_dir=capture_dir,
            packet_file=packet_file,
            socket_recv_buffer=actual_recv_buffer,
            started_at_ns=started_at_ns,
            stopped_at_ns=stopped_at_ns,
            packets=packets,
            bytes_received=bytes_received,
            peers=peers,
            status=status,
            max_inter_packet_gap_ns=max_inter_packet_gap_ns,
            inter_packet_gap_counts=inter_packet_gap_counts,
            writer_queue_peak=writer_queue_peak,
            error=error,
        )
        try:
            atomic_write_text(manifest_file, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        except Exception:
            pass
        try:
            if current_pid_file.exists() and current_pid_file.read_text(encoding="utf-8").strip() == str(os.getpid()):
                current_pid_file.unlink()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
