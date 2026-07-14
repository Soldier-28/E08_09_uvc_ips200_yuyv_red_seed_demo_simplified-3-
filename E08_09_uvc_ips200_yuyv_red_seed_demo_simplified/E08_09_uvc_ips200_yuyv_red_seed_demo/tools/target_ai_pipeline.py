#!/usr/bin/env python3
"""
目标分类半自动采图、整理、训练和 NCNN 导出工具。

设计目标：
1. 新电脑只需要一个 Python 虚拟环境即可完成全部流程。
2. 采图阶段复用板端现成的自动裁剪能力，PC 端负责分段触发与回收数据。
3. 训练阶段沿用当前 tiny_classifier 的固定网络结构，导出直接覆盖板端可用的
   `tiny_classifier_fp32.ncnn.param/.bin` 与 `tiny_classifier_labels.txt`。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_DIR = SCRIPT_PATH.parent.parent
USER_DIR = PROJECT_DIR / "user"
MODEL_DIR = PROJECT_DIR / "model"
WORKSPACE_DIR_DEFAULT = PROJECT_DIR / "target_ai_workspace"
CAPTURE_ROOT_REMOTE_DEFAULT = "/home/root/target_images"
REMOTE_PATH_DEFAULT = "/home/root"
REMOTE_USER_DEFAULT = "root"
VIEWER_IP_DEFAULT = "192.168.5.33"
VIEWER_PORT_DEFAULT = 19090
LABELS_DEFAULT = ("ambulance", "armoured", "explosive", "firearms", "first_aid_kit", "telescope")
IMAGE_SIZE_DEFAULT = 64
NORMALIZE_MEAN = (0.485, 0.456, 0.406)
NORMALIZE_STD = (0.229, 0.224, 0.225)
IMAGE_EXTENSIONS = {".bmp", ".png", ".jpg", ".jpeg"}


NCNN_PARAM_TEMPLATE = """7767517
17 17
Input                    in0                      0 1 in0
Convolution              convrelu_0               1 1 in0 1 0=9 1=3 11=3 12=1 13=2 14=1 2=1 3=2 4=1 5=1 6=243 9=1
ConvolutionDepthWise     convdwrelu_0             1 1 1 2 0=9 1=3 11=3 12=1 13=1 14=1 2=1 3=1 4=1 5=1 6=81 7=9 9=1
Convolution              convrelu_1               1 1 2 3 0=12 1=1 11=1 12=1 13=1 14=0 2=1 3=1 4=0 5=1 6=108 9=1
ConvolutionDepthWise     convdwrelu_1             1 1 3 4 0=12 1=3 11=3 12=1 13=2 14=1 2=1 3=2 4=1 5=1 6=108 7=12 9=1
Convolution              convrelu_2               1 1 4 5 0=18 1=1 11=1 12=1 13=1 14=0 2=1 3=1 4=0 5=1 6=216 9=1
ConvolutionDepthWise     convdwrelu_2             1 1 5 6 0=18 1=3 11=3 12=1 13=1 14=1 2=1 3=1 4=1 5=1 6=162 7=18 9=1
Convolution              convrelu_3               1 1 6 7 0=24 1=1 11=1 12=1 13=1 14=0 2=1 3=1 4=0 5=1 6=432 9=1
ConvolutionDepthWise     convdwrelu_3             1 1 7 8 0=24 1=3 11=3 12=1 13=2 14=1 2=1 3=2 4=1 5=1 6=216 7=24 9=1
Convolution              convrelu_4               1 1 8 9 0=36 1=1 11=1 12=1 13=1 14=0 2=1 3=1 4=0 5=1 6=864 9=1
ConvolutionDepthWise     convdwrelu_4             1 1 9 10 0=36 1=3 11=3 12=1 13=1 14=1 2=1 3=1 4=1 5=1 6=324 7=36 9=1
Convolution              convrelu_5               1 1 10 11 0=36 1=1 11=1 12=1 13=1 14=0 2=1 3=1 4=0 5=1 6=1296 9=1
Convolution              convrelu_6               1 1 11 12 0=48 1=1 11=1 12=1 13=1 14=0 2=1 3=1 4=0 5=1 6=1728 9=1
Pooling                  gap_0                    1 1 12 13 0=1 4=1
Reshape                  reshape_21               1 1 13 14 0=1 1=1 2=-1
Flatten                  flatten_22               1 1 14 15
InnerProduct             linear_8                 1 1 15 out0 0={num_classes} 1=1 2={weight_data_size}
"""


def print_info(message: str) -> None:
    print(f"[INFO] {message}", flush=True)


def print_warn(message: str) -> None:
    print(f"[WARN] {message}", flush=True)


def timestamp_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def normalize_labels(labels: Iterable[str]) -> list[str]:
    result: list[str] = []
    for label in labels:
        normalized = label.strip().lower()
        if not normalized:
            continue
        if normalized in result:
            continue
        result.append(normalized)
    if not result:
        raise ValueError("标签列表不能为空")
    return result


def shell_join(parts: Iterable[str]) -> str:
    return " ".join(subprocess.list2cmdline([part]) for part in parts)


def run_command(
    command: list[str],
    *,
    cwd: Path | None = None,
    check: bool = True,
    capture_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    print_info(f"执行命令: {shell_join(command)}")
    return subprocess.run(
        command,
        cwd=str(cwd) if cwd is not None else None,
        check=check,
        text=True,
        capture_output=capture_output,
    )


def build_ssh_target(user: str, host: str) -> str:
    return f"{user}@{host}"


def ssh_run(
    user: str,
    host: str,
    remote_command: str,
    *,
    capture_output: bool = False,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    return run_command(
        ["ssh", build_ssh_target(user, host), remote_command],
        capture_output=capture_output,
        check=check,
    )


def stream_ssh_process(user: str, host: str, remote_command: str, log_path: Path) -> int:
    print_info(f"远程前台运行: {remote_command}")
    ensure_dir(log_path.parent)
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            ["ssh", build_ssh_target(user, host), remote_command],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            log_file.write(line)
        return process.wait()


def scp_pull_dir(user: str, host: str, remote_dir: str, local_dir: Path) -> None:
    ensure_dir(local_dir)
    remote_dir_clean = remote_dir.rstrip("/")
    remote_basename = remote_dir_clean.rsplit("/", maxsplit=1)[-1]
    if not remote_basename:
        raise ValueError(f"无法解析远程目录名: {remote_dir}")

    with tempfile.TemporaryDirectory(
        prefix=f"{local_dir.name}_scp_",
        dir=str(local_dir.parent),
    ) as temporary_parent:
        temporary_parent_path = Path(temporary_parent)
        run_command(
            [
                "scp",
                "-O",
                "-r",
                f"{build_ssh_target(user, host)}:{remote_dir_clean}",
                str(temporary_parent_path),
            ]
        )

        copied_dir = temporary_parent_path / remote_basename
        if not copied_dir.is_dir():
            raise RuntimeError(f"scp 未拉回预期目录: {copied_dir}")

        for item in copied_dir.iterdir():
            destination = local_dir / item.name
            if destination.exists():
                if destination.is_dir():
                    shutil.rmtree(destination)
                else:
                    destination.unlink()
            shutil.move(str(item), str(destination))


def save_json(path: Path, payload: dict) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def list_images(path: Path) -> list[Path]:
    return sorted(
        file
        for file in path.rglob("*")
        if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
    )


@dataclass
class SessionLayout:
    session_dir: Path
    raw_dir: Path
    dataset_dir: Path
    logs_dir: Path
    train_runs_dir: Path
    export_dir: Path


def session_layout(workspace_dir: Path, session_name: str) -> SessionLayout:
    session_dir = ensure_dir(workspace_dir / "captures" / session_name)
    return SessionLayout(
        session_dir=session_dir,
        raw_dir=ensure_dir(session_dir / "raw"),
        dataset_dir=session_dir / "dataset",
        logs_dir=ensure_dir(session_dir / "board_logs"),
        train_runs_dir=ensure_dir(session_dir / "training_runs"),
        export_dir=ensure_dir(session_dir / "exported_model"),
    )


def infer_session_name(session_arg: str | None) -> str:
    return session_arg if session_arg else timestamp_tag()


def resolve_existing_capture_session_name(workspace_dir: Path, session_arg: str | None) -> str:
    if session_arg:
        return session_arg

    captures_dir = workspace_dir / "captures"
    if not captures_dir.is_dir():
        raise FileNotFoundError(
            f"未找到采图会话目录: {captures_dir}，请用 --session-name 指定已有会话"
        )

    candidates = [path for path in captures_dir.iterdir() if path.is_dir()]
    if not candidates:
        raise FileNotFoundError(
            f"未找到采图会话: {captures_dir}，请先采图或用 --session-name 指定已有会话"
        )

    latest = max(candidates, key=lambda path: (path.stat().st_mtime, path.name))
    return latest.name


def discover_raw_labels(raw_dir: Path) -> list[str]:
    labels = sorted(path.name for path in raw_dir.iterdir() if path.is_dir())
    return labels if labels else list(LABELS_DEFAULT)


def prepare_board_binary(
    remote_ip: str,
    remote_user: str,
    crop_bottom_rows: int,
    model_prefix: str,
) -> None:
    build_script = USER_DIR / "build.sh"
    command = [
        "bash",
        str(build_script),
        remote_ip,
        "--no-viewer",
        "--no-control-thread",
        "--no-run",
        "--crop-bottom-rows",
        str(crop_bottom_rows),
        "--target-ai-model-prefix",
        model_prefix,
    ]
    run_command(command, cwd=USER_DIR)
    if remote_user != REMOTE_USER_DEFAULT:
        print_warn(
            "prepare-board 仍复用 build.sh 默认 root 上传账号。"
            "若板端不是 root，请先手工调整 build.sh 或自行上传。"
        )


def write_session_manifest(layout: SessionLayout, payload: dict) -> None:
    save_json(layout.session_dir / "session_manifest.json", payload)


def command_capture(args: argparse.Namespace) -> dict:
    labels = normalize_labels(args.labels)
    workspace_dir = ensure_dir(args.workspace_dir)
    layout = session_layout(workspace_dir, infer_session_name(args.session_name))

    if args.prepare_board:
        prepare_board_binary(
            remote_ip=args.remote_ip,
            remote_user=args.remote_user,
            crop_bottom_rows=args.crop_bottom_rows,
            model_prefix=args.model_prefix,
        )

    manifest = {
        "session_name": layout.session_dir.name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "remote_ip": args.remote_ip,
        "remote_user": args.remote_user,
        "remote_path": args.remote_path,
        "remote_capture_root": args.remote_capture_root,
        "labels": labels,
        "per_label_max": args.per_label_max,
        "capture_step": args.capture_step,
        "capture_interval_ms": args.capture_interval_ms,
        "crop_bottom_rows": args.crop_bottom_rows,
        "model_prefix": args.model_prefix,
        "with_viewer": args.with_viewer,
        "viewer_ip": args.viewer_ip,
        "viewer_port": args.viewer_port,
        "interactive": args.interactive,
        "counts": {},
    }

    print_info(f"采图会话目录: {layout.session_dir}")
    print_info(f"本地原始样本目录: {layout.raw_dir}")

    if args.interactive:
        # 交互模式：一次性启动板端，用户通过键盘自由切换标签和启停。
        print_info("交互式采集模式")
        print_info("板端按键: 1-6 选标签 | Space 开始/暂停 | s 停止当前 | q 退出 | p 打印状态")
        print_info(f"标签对照: 1=ambulance 2=armoured 3=explosive 4=firearms 5=first_aid_kit 6=telescope")
        print_info("在板端终端中操作，完成后按 q 退出，PC 端将自动拉取所有样本。")

        remote_raw_root = f"{args.remote_capture_root}/raw"
        cleanup_command = (
            f"pkill -f '{args.program_name}' >/dev/null 2>&1 || true; "
            f"mkdir -p '{remote_raw_root}'"
        )
        ssh_run(args.remote_user, args.remote_ip, cleanup_command)

        remote_program_command = [
            f"cd '{args.remote_path}'",
            f"chmod +x '{args.program_name}'",
            (
                f"./'{args.program_name}'"
                f" --interactive-capture"
                f" --capture-step {args.capture_step}"
                f" --capture-interval-ms {args.capture_interval_ms}"
                f" --capture-max {args.per_label_max}"
                f" --crop-bottom-rows {args.crop_bottom_rows}"
                f" --target-ai-model-prefix {args.model_prefix}"
                f" --no-control-thread"
            ),
        ]
        if args.with_viewer:
            remote_program_command[-1] += (
                f" --viewer-ip {args.viewer_ip}"
                f" --viewer-port {args.viewer_port}"
            )
        else:
            remote_program_command[-1] += " --no-viewer"

        if args.auto_exposure:
            remote_program_command[-1] += " --auto-exposure 1"
        else:
            remote_program_command[-1] += f" --auto-exposure 0 --exposure {args.manual_exposure}"

        remote_command = " && ".join(remote_program_command)
        log_path = layout.logs_dir / "interactive_capture.log"
        exit_code = stream_ssh_process(args.remote_user, args.remote_ip, remote_command, log_path)
        if exit_code != 0 and exit_code != -15:  # SIGTERM is expected for interactive exit
            print_warn(f"交互采图退出码 {exit_code}，继续拉取已保存的样本")

        # 拉取所有标签目录。
        for label in labels:
            remote_label_dir = f"{remote_raw_root}/{label}"
            local_label_dir = layout.raw_dir / label
            if local_label_dir.exists():
                shutil.rmtree(local_label_dir)
            ensure_dir(local_label_dir)
            try:
                scp_pull_dir(args.remote_user, args.remote_ip, remote_label_dir, local_label_dir)
                image_count = len(list_images(local_label_dir))
            except Exception:
                print_warn(f"{label} 拉取失败或目录为空，跳过")
                image_count = 0
            manifest["counts"][label] = image_count
            print_info(f"{label}: {image_count} 张图片")

    else:
        # 传统模式：逐标签顺序采集。
        for index, label in enumerate(labels, start=1):
            input(
                f"\n[{index}/{len(labels)}] 请把类别 {label} 放到镜头前，"
                "确认板端和相机就绪后按回车开始采集..."
            )

            remote_raw_dir = f"{args.remote_capture_root}/raw/{label}"
            cleanup_command = (
                f"pkill -f '{args.program_name}' >/dev/null 2>&1 || true; "
                f"rm -rf '{remote_raw_dir}' && mkdir -p '{remote_raw_dir}'"
            )
            ssh_run(args.remote_user, args.remote_ip, cleanup_command)

            remote_program_command = [
                f"cd '{args.remote_path}'",
                f"chmod +x '{args.program_name}'",
                (
                    f"./'{args.program_name}'"
                    f" --capture-target-samples"
                    f" --capture-step {args.capture_step}"
                    f" --capture-interval-ms {args.capture_interval_ms}"
                    f" --capture-max {args.per_label_max}"
                    f" --capture-target-label {label}"
                    f" --crop-bottom-rows {args.crop_bottom_rows}"
                    f" --target-ai-model-prefix {args.model_prefix}"
                    f" --no-control-thread"
                ),
            ]
            if args.with_viewer:
                remote_program_command[-1] += (
                    f" --viewer-ip {args.viewer_ip}"
                    f" --viewer-port {args.viewer_port}"
                )
            else:
                remote_program_command[-1] += " --no-viewer"

            if args.auto_exposure:
                remote_program_command[-1] += " --auto-exposure 1"
            else:
                remote_program_command[-1] += f" --auto-exposure 0 --exposure {args.manual_exposure}"

            remote_command = " && ".join(remote_program_command)
            log_path = layout.logs_dir / f"{label}.log"
            exit_code = stream_ssh_process(args.remote_user, args.remote_ip, remote_command, log_path)
            if exit_code != 0:
                raise RuntimeError(f"类别 {label} 的远程采图失败，退出码 {exit_code}")

            local_label_dir = layout.raw_dir / label
            if local_label_dir.exists():
                shutil.rmtree(local_label_dir)
            ensure_dir(local_label_dir)
            scp_pull_dir(args.remote_user, args.remote_ip, remote_raw_dir, local_label_dir)
            image_count = len(list_images(local_label_dir))
            manifest["counts"][label] = image_count
            print_info(f"{label} 采图完成，本地已获取 {image_count} 张图片")

    write_session_manifest(layout, manifest)
    print_info(f"采图完成，manifest 已写入: {layout.session_dir / 'session_manifest.json'}")
    return manifest


def split_counts(total: int, train_ratio: float, val_ratio: float, test_ratio: float) -> tuple[int, int, int]:
    if total <= 0:
        return 0, 0, 0

    ratio_sum = train_ratio + val_ratio + test_ratio
    if ratio_sum <= 0.0:
        raise ValueError("train/val/test 比例之和必须大于 0")

    ratios = [train_ratio / ratio_sum, val_ratio / ratio_sum, test_ratio / ratio_sum]
    raw_counts = [ratio * total for ratio in ratios]
    base = [math.floor(value) for value in raw_counts]
    remainder = total - sum(base)
    fractional_order = sorted(
        range(len(raw_counts)),
        key=lambda index: raw_counts[index] - base[index],
        reverse=True,
    )
    for offset in range(remainder):
        base[fractional_order[offset]] += 1
    train_count, val_count, test_count = map(int, base)

    if total >= 3:
        if train_count == 0:
            train_count = 1
            if val_count > test_count and val_count > 0:
                val_count -= 1
            elif test_count > 0:
                test_count -= 1
        if val_count == 0:
            val_count = 1
            if train_count > test_count and train_count > 1:
                train_count -= 1
            elif test_count > 0:
                test_count -= 1
        if test_count == 0:
            test_count = 1
            if train_count > val_count and train_count > 1:
                train_count -= 1
            elif val_count > 1:
                val_count -= 1

    return train_count, val_count, test_count


def command_organize(args: argparse.Namespace) -> dict:
    layout = session_layout(args.workspace_dir, args.session_name)
    labels = normalize_labels(args.labels)
    random.seed(args.seed)

    if layout.dataset_dir.exists():
        if args.force:
            shutil.rmtree(layout.dataset_dir)
        else:
            raise FileExistsError(f"数据集目录已存在，请先删除或加 --force: {layout.dataset_dir}")

    split_manifest: dict[str, dict[str, int]] = {}
    for label in labels:
        images = list_images(layout.raw_dir / label)
        if len(images) < args.min_images_per_label:
            raise RuntimeError(
                f"类别 {label} 只有 {len(images)} 张图，低于要求的 {args.min_images_per_label} 张"
            )

        shuffled = images[:]
        random.shuffle(shuffled)
        train_count, val_count, test_count = split_counts(
            len(shuffled), args.train_ratio, args.val_ratio, args.test_ratio
        )
        split_groups = {
            "train": shuffled[:train_count],
            "val": shuffled[train_count : train_count + val_count],
            "test": shuffled[train_count + val_count : train_count + val_count + test_count],
        }

        for split_name, split_images in split_groups.items():
            target_dir = ensure_dir(layout.dataset_dir / split_name / label)
            for source in split_images:
                shutil.copy2(source, target_dir / source.name)

        split_manifest[label] = {
            "total": len(shuffled),
            "train": len(split_groups["train"]),
            "val": len(split_groups["val"]),
            "test": len(split_groups["test"]),
        }

    payload = {
        "session_name": args.session_name,
        "labels": labels,
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "test_ratio": args.test_ratio,
        "seed": args.seed,
        "counts": split_manifest,
    }
    save_json(layout.session_dir / "dataset_manifest.json", payload)
    print_info(f"数据整理完成，目录: {layout.dataset_dir}")
    return payload


def import_torch_stack() -> tuple[object, object, object, object]:
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader
        from torchvision import datasets, transforms
    except ImportError as exc:
        raise RuntimeError(
            "缺少训练依赖，请先执行 tools/setup_target_ai_env.sh 安装环境。"
        ) from exc
    return torch, nn, DataLoader, (datasets, transforms)


CONV_LAYER_SPECS = (
    (3, 9, 3, 2, 1, 1),
    (9, 9, 3, 1, 1, 9),
    (9, 12, 1, 1, 0, 1),
    (12, 12, 3, 2, 1, 12),
    (12, 18, 1, 1, 0, 1),
    (18, 18, 3, 1, 1, 18),
    (18, 24, 1, 1, 0, 1),
    (24, 24, 3, 2, 1, 24),
    (24, 36, 1, 1, 0, 1),
    (36, 36, 3, 1, 1, 36),
    (36, 36, 1, 1, 0, 1),
    (36, 48, 1, 1, 0, 1),
)


def build_model(nn_module: object, num_classes: int, *, use_batch_norm: bool = False) -> object:
    nn = nn_module

    class TinyClassifierNet(nn.Module):
        def __init__(self, class_count: int) -> None:
            super().__init__()
            layers = []
            for in_channels, out_channels, kernel_size, stride, padding, groups in CONV_LAYER_SPECS:
                layers.append(
                    nn.Conv2d(
                        in_channels,
                        out_channels,
                        kernel_size=kernel_size,
                        stride=stride,
                        padding=padding,
                        groups=groups,
                        bias=not use_batch_norm,
                    )
                )
                if use_batch_norm:
                    layers.append(nn.BatchNorm2d(out_channels))
                layers.append(nn.ReLU(inplace=True))
            self.features = nn.Sequential(*layers)
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.classifier = nn.Linear(48, class_count, bias=True)

        def forward(self, inputs):  # type: ignore[no-untyped-def]
            outputs = self.features(inputs)
            outputs = self.pool(outputs)
            outputs = outputs.view(outputs.size(0), -1)
            return self.classifier(outputs)

    return TinyClassifierNet(num_classes)


def fold_batch_norm_for_export(nn_module: object, model: object, num_classes: int) -> object:
    nn = nn_module
    inference_model = build_model(nn, num_classes, use_batch_norm=False)

    training_conv_layers = [module for module in model.features if isinstance(module, nn.Conv2d)]
    training_bn_layers = [module for module in model.features if isinstance(module, nn.BatchNorm2d)]
    inference_conv_layers = [module for module in inference_model.features if isinstance(module, nn.Conv2d)]

    if len(training_conv_layers) != len(CONV_LAYER_SPECS):
        raise RuntimeError(f"训练模型卷积层数量异常: {len(training_conv_layers)}")
    if len(training_bn_layers) != len(CONV_LAYER_SPECS):
        raise RuntimeError(f"训练模型 BN 层数量异常: {len(training_bn_layers)}")
    if len(inference_conv_layers) != len(CONV_LAYER_SPECS):
        raise RuntimeError(f"导出模型卷积层数量异常: {len(inference_conv_layers)}")

    for source_conv, source_bn, target_conv in zip(
        training_conv_layers,
        training_bn_layers,
        inference_conv_layers,
    ):
        conv_bias = (
            source_conv.bias
            if source_conv.bias is not None
            else source_conv.weight.new_zeros(source_conv.weight.size(0))
        )
        scale = source_bn.weight / (source_bn.running_var + source_bn.eps).sqrt()
        folded_weight = source_conv.weight * scale.reshape(-1, 1, 1, 1)
        folded_bias = (conv_bias - source_bn.running_mean) * scale + source_bn.bias

        target_conv.weight.data.copy_(folded_weight.detach())
        target_conv.bias.data.copy_(folded_bias.detach())

    inference_model.classifier.load_state_dict(model.classifier.state_dict())
    return inference_model


def evaluate_model(
    torch_module: object,
    model: object,
    loader: object,
    criterion: object,
    device: str,
    class_count: int,
) -> dict:
    torch = torch_module
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    confusion = [[0 for _ in range(class_count)] for _ in range(class_count)]

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            logits = model(images)
            loss = criterion(logits, targets)
            predictions = torch.argmax(logits, dim=1)

            batch_size = int(targets.size(0))
            total_loss += float(loss.item()) * batch_size
            total_correct += int((predictions == targets).sum().item())
            total_count += batch_size

            targets_cpu = targets.detach().cpu().tolist()
            predictions_cpu = predictions.detach().cpu().tolist()
            for target, prediction in zip(targets_cpu, predictions_cpu):
                confusion[int(target)][int(prediction)] += 1

    average_loss = total_loss / total_count if total_count else math.inf
    accuracy = total_correct / total_count if total_count else 0.0
    return {
        "loss": average_loss,
        "accuracy": accuracy,
        "count": total_count,
        "confusion_matrix": confusion,
    }


def command_train(args: argparse.Namespace) -> dict:
    torch, nn, DataLoader, torchvision_stack = import_torch_stack()
    datasets, transforms = torchvision_stack

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    layout = session_layout(args.workspace_dir, args.session_name)
    dataset_dir = layout.dataset_dir
    if not dataset_dir.exists():
        raise FileNotFoundError(f"未找到数据集目录，请先执行 organize: {dataset_dir}")

    train_transform = transforms.Compose(
        [
            transforms.Resize((args.image_size, args.image_size)),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.RandomAffine(degrees=8, translate=(0.06, 0.06), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((args.image_size, args.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
        ]
    )

    train_dataset = datasets.ImageFolder(str(dataset_dir / "train"), transform=train_transform)
    val_dataset = datasets.ImageFolder(str(dataset_dir / "val"), transform=eval_transform)
    test_dataset = datasets.ImageFolder(str(dataset_dir / "test"), transform=eval_transform)

    labels = list(train_dataset.classes)
    if labels != list(val_dataset.classes) or labels != list(test_dataset.classes):
        raise RuntimeError("train/val/test 标签集合不一致，无法训练")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=False,
    )

    device = (
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    model = build_model(nn, len(labels), use_batch_norm=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    run_dir = ensure_dir(layout.train_runs_dir / f"run_{timestamp_tag()}")
    history_rows: list[dict] = []
    best_state = None
    best_key = (-1.0, float("inf"))
    best_metrics: dict | None = None

    print_info(f"开始训练，device={device} labels={labels} run_dir={run_dir}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_total = 0.0
        train_correct = 0
        train_count = 0

        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            batch_size = int(targets.size(0))
            train_loss_total += float(loss.item()) * batch_size
            predictions = torch.argmax(logits, dim=1)
            train_correct += int((predictions == targets).sum().item())
            train_count += batch_size

        train_loss = train_loss_total / train_count if train_count else math.inf
        train_acc = train_correct / train_count if train_count else 0.0
        val_metrics = evaluate_model(torch, model, val_loader, criterion, device, len(labels))

        epoch_row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
        }
        history_rows.append(epoch_row)
        print_info(
            "epoch={epoch} train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            "val_loss={val_loss:.4f} val_acc={val_acc:.4f}".format(
                epoch=epoch,
                train_loss=train_loss,
                train_acc=train_acc,
                val_loss=val_metrics["loss"],
                val_acc=val_metrics["accuracy"],
            )
        )

        current_key = (float(val_metrics["accuracy"]), -float(val_metrics["loss"]))
        if current_key > best_key:
            best_key = current_key
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_metrics = val_metrics

    if best_state is None or best_metrics is None:
        raise RuntimeError("训练过程中没有得到可用模型")

    model.load_state_dict(best_state)
    test_metrics = evaluate_model(torch, model, test_loader, criterion, device, len(labels))
    folded_model = fold_batch_norm_for_export(nn, model.cpu(), len(labels))
    folded_state = {key: value.detach().cpu().clone() for key, value in folded_model.state_dict().items()}

    history_path = run_dir / "history.csv"
    with history_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy"],
        )
        writer.writeheader()
        writer.writerows(history_rows)

    checkpoint_payload = {
        "state_dict": folded_state,
        "labels": labels,
        "image_size": args.image_size,
        "normalize_mean": NORMALIZE_MEAN,
        "normalize_std": NORMALIZE_STD,
        "val_metrics": best_metrics,
        "test_metrics": test_metrics,
        "session_name": args.session_name,
        "training_uses_batch_norm": True,
        "batch_norm_folded_for_export": True,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    checkpoint_path = run_dir / "best_model.pt"
    torch.save(checkpoint_payload, checkpoint_path)

    summary = {
        "session_name": args.session_name,
        "run_dir": str(run_dir),
        "checkpoint_path": str(checkpoint_path),
        "labels": labels,
        "image_size": args.image_size,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "device": device,
        "training_uses_batch_norm": True,
        "batch_norm_folded_for_export": True,
        "dataset_counts": {
            "train": len(train_dataset),
            "val": len(val_dataset),
            "test": len(test_dataset),
        },
        "best_val_metrics": best_metrics,
        "test_metrics": test_metrics,
    }
    save_json(run_dir / "training_summary.json", summary)
    print_info(f"训练完成，最优 checkpoint: {checkpoint_path}")
    return summary


def tensor_to_f32_bytes(tensor: object) -> bytes:
    flattened = tensor.detach().cpu().contiguous().view(-1).tolist()
    return struct.pack(f"<{len(flattened)}f", *flattened)


def export_checkpoint_to_ncnn(
    checkpoint_path: Path,
    output_dir: Path,
    model_prefix: str,
) -> dict:
    torch, nn, _data_loader, _torchvision_stack = import_torch_stack()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    labels = list(checkpoint["labels"])
    model = build_model(nn, len(labels))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    conv_layers = [module for module in model.features if isinstance(module, nn.Conv2d)]
    expected_conv_count = 12
    if len(conv_layers) != expected_conv_count:
        raise RuntimeError(f"导出器期望 {expected_conv_count} 个卷积层，实际得到 {len(conv_layers)} 个")

    output_dir = ensure_dir(output_dir)
    param_path = output_dir / f"{model_prefix}.ncnn.param"
    bin_path = output_dir / f"{model_prefix}.ncnn.bin"
    labels_path = output_dir / "tiny_classifier_labels.txt"

    with bin_path.open("wb") as file:
        for layer in conv_layers:
            file.write(struct.pack("<I", 0))
            file.write(tensor_to_f32_bytes(layer.weight))
            file.write(tensor_to_f32_bytes(layer.bias))
        file.write(struct.pack("<I", 0))
        file.write(tensor_to_f32_bytes(model.classifier.weight))
        file.write(tensor_to_f32_bytes(model.classifier.bias))

    param_text = NCNN_PARAM_TEMPLATE.format(
        num_classes=len(labels),
        weight_data_size=48 * len(labels),
    )
    param_path.write_text(param_text, encoding="utf-8")
    labels_path.write_text("\n".join(labels) + "\n", encoding="utf-8")

    export_summary = {
        "checkpoint_path": str(checkpoint_path),
        "output_dir": str(output_dir),
        "model_prefix": model_prefix,
        "param_path": str(param_path),
        "bin_path": str(bin_path),
        "labels_path": str(labels_path),
        "labels": labels,
        "image_size": checkpoint.get("image_size", IMAGE_SIZE_DEFAULT),
    }
    save_json(output_dir / "export_summary.json", export_summary)
    return export_summary


def command_export(args: argparse.Namespace) -> dict:
    checkpoint_path = Path(args.checkpoint_path).resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"未找到 checkpoint: {checkpoint_path}")

    output_dir = Path(args.output_dir).resolve()
    result = export_checkpoint_to_ncnn(checkpoint_path, output_dir, args.model_prefix)
    print_info(f"NCNN 导出完成: {result['param_path']} / {result['bin_path']}")
    return result


def command_status(args: argparse.Namespace) -> dict:
    workspace_dir = Path(args.workspace_dir).resolve()
    session_name = resolve_existing_capture_session_name(workspace_dir, args.session_name)
    raw_dir = workspace_dir / "captures" / session_name / "raw"
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"未找到原始样本目录: {raw_dir}")

    labels = normalize_labels(args.labels) if args.labels else discover_raw_labels(raw_dir)
    counts = {}

    print_info(f"采图会话: {session_name}")
    print_info(f"原始样本目录: {raw_dir}")
    for label in labels:
        label_dir = raw_dir / label
        count = len(list_images(label_dir)) if label_dir.is_dir() else 0
        counts[label] = count
        print(f"{label}: {count}", flush=True)
        if not label_dir.is_dir():
            print_warn(f"类别目录不存在: {label_dir}")

    return {
        "session_name": session_name,
        "raw_dir": str(raw_dir),
        "counts": counts,
    }


def resolve_latest_checkpoint(session_name: str, workspace_dir: Path) -> Path:
    layout = session_layout(workspace_dir, session_name)
    candidates = sorted(layout.train_runs_dir.glob("run_*/best_model.pt"))
    if not candidates:
        raise FileNotFoundError(f"未找到训练 checkpoint，请先执行 train: {layout.train_runs_dir}")
    return candidates[-1]


def command_full(args: argparse.Namespace) -> dict:
    capture_result = command_capture(args)
    organize_args = argparse.Namespace(
        workspace_dir=args.workspace_dir,
        session_name=infer_session_name(args.session_name),
        labels=args.labels,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        force=args.force_dataset,
        min_images_per_label=args.min_images_per_label,
    )
    organize_result = command_organize(organize_args)
    train_args = argparse.Namespace(
        workspace_dir=args.workspace_dir,
        session_name=infer_session_name(args.session_name),
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        image_size=args.image_size,
        num_workers=args.num_workers,
        seed=args.seed,
        device=args.device,
    )
    train_result = command_train(train_args)
    export_result = export_checkpoint_to_ncnn(
        checkpoint_path=Path(train_result["checkpoint_path"]),
        output_dir=Path(args.export_output_dir).resolve(),
        model_prefix=args.model_prefix,
    )

    summary = {
        "capture": capture_result,
        "organize": organize_result,
        "train": train_result,
        "export": export_result,
    }

    export_dir = Path(args.export_output_dir).resolve()
    save_json(export_dir / "full_pipeline_summary.json", summary)
    print_info("全流程完成。可以直接重新执行 build.sh 上传最新 model/ 目录上板。")
    return summary


def add_common_workspace_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--workspace-dir",
        type=Path,
        default=WORKSPACE_DIR_DEFAULT,
        help=f"PC 端采图/训练工作目录，默认: {WORKSPACE_DIR_DEFAULT}",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="目标分类采图、训练、导出一体化工具")
    subparsers = parser.add_subparsers(dest="command", required=True)

    capture_parser = subparsers.add_parser("capture", help="分段半自动采图并从板端拉回图片")
    add_common_workspace_argument(capture_parser)
    capture_parser.add_argument("--session-name", default=None, help="采图会话名，默认自动时间戳")
    capture_parser.add_argument("--remote-ip", required=True, help="板端 IP")
    capture_parser.add_argument("--remote-user", default=REMOTE_USER_DEFAULT, help="板端 SSH 用户名")
    capture_parser.add_argument("--remote-path", default=REMOTE_PATH_DEFAULT, help="板端程序目录")
    capture_parser.add_argument(
        "--remote-capture-root",
        default=CAPTURE_ROOT_REMOTE_DEFAULT,
        help=f"板端样本保存根目录，默认: {CAPTURE_ROOT_REMOTE_DEFAULT}",
    )
    capture_parser.add_argument(
        "--program-name",
        default=PROJECT_DIR.name,
        help=f"板端可执行文件名，默认: {PROJECT_DIR.name}",
    )
    capture_parser.add_argument(
        "--labels",
        nargs="+",
        default=list(LABELS_DEFAULT),
        help="需要采集的类别列表，按输入顺序分段采集",
    )
    capture_parser.add_argument("--per-label-max", type=int, default=120, help="每个类别最多采集多少张")
    capture_parser.add_argument("--capture-step", type=int, default=1, help="每 N 次检测保存一张")
    capture_parser.add_argument("--capture-interval-ms", type=int, default=250, help="相邻两次保存的最小间隔")
    capture_parser.add_argument("--crop-bottom-rows", type=int, default=65, help="沿用板端底部裁切行数")
    capture_parser.add_argument("--model-prefix", default="tiny_classifier_fp32", help="板端运行时模型前缀")
    capture_parser.add_argument(
        "--with-viewer",
        action="store_true",
        help="采图时保持上位机 UDP viewer 画面发送",
    )
    capture_parser.add_argument(
        "--viewer-ip",
        default=VIEWER_IP_DEFAULT,
        help=f"上位机 viewer 的电脑 IP，默认: {VIEWER_IP_DEFAULT}",
    )
    capture_parser.add_argument(
        "--viewer-port",
        type=int,
        default=VIEWER_PORT_DEFAULT,
        help=f"上位机 viewer 的 UDP 端口，默认: {VIEWER_PORT_DEFAULT}",
    )
    capture_parser.add_argument(
        "--prepare-board",
        action="store_true",
        help="采图前先调用 build.sh 完成编译和上传",
    )
    capture_parser.add_argument("--auto-exposure", action="store_true", help="采图时启用自动曝光")
    capture_parser.add_argument("--manual-exposure", type=int, default=120, help="手动曝光值")
    capture_parser.add_argument(
        "--interactive",
        action="store_true",
        help="交互式采集模式：键盘 1-6 切换标签，Space 启停，q 退出",
    )
    capture_parser.set_defaults(func=command_capture)

    organize_parser = subparsers.add_parser("organize", help="把原始图整理为 train/val/test")
    add_common_workspace_argument(organize_parser)
    organize_parser.add_argument("--session-name", required=True, help="已有采图会话名")
    organize_parser.add_argument(
        "--labels",
        nargs="+",
        default=list(LABELS_DEFAULT),
        help="参与整理的标签列表",
    )
    organize_parser.add_argument("--train-ratio", type=float, default=0.7, help="训练集比例")
    organize_parser.add_argument("--val-ratio", type=float, default=0.15, help="验证集比例")
    organize_parser.add_argument("--test-ratio", type=float, default=0.15, help="测试集比例")
    organize_parser.add_argument("--seed", type=int, default=20260423, help="随机种子")
    organize_parser.add_argument("--min-images-per-label", type=int, default=30, help="每类最少图片数")
    organize_parser.add_argument("--force", action="store_true", help="覆盖已有 dataset 目录")
    organize_parser.set_defaults(func=command_organize)

    train_parser = subparsers.add_parser("train", help="训练 tiny classifier")
    add_common_workspace_argument(train_parser)
    train_parser.add_argument("--session-name", required=True, help="已有采图会话名")
    train_parser.add_argument("--epochs", type=int, default=40, help="训练轮数")
    train_parser.add_argument("--batch-size", type=int, default=32, help="batch size")
    train_parser.add_argument("--learning-rate", type=float, default=1e-3, help="学习率")
    train_parser.add_argument("--weight-decay", type=float, default=1e-4, help="权重衰减")
    train_parser.add_argument("--image-size", type=int, default=IMAGE_SIZE_DEFAULT, help="训练输入尺寸")
    train_parser.add_argument("--num-workers", type=int, default=2, help="DataLoader worker 数")
    train_parser.add_argument("--seed", type=int, default=20260423, help="随机种子")
    train_parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="训练设备，默认自动选择",
    )
    train_parser.set_defaults(func=command_train)

    export_parser = subparsers.add_parser("export", help="把 best_model.pt 导出成 NCNN 模型")
    export_parser.add_argument("--checkpoint-path", required=True, help="训练得到的 checkpoint 路径")
    export_parser.add_argument("--output-dir", default=str(MODEL_DIR), help=f"导出目录，默认: {MODEL_DIR}")
    export_parser.add_argument("--model-prefix", default="tiny_classifier_fp32", help="导出模型前缀")
    export_parser.set_defaults(func=command_export)

    status_parser = subparsers.add_parser("status", help="查看已有采图会话的原始样本数量")
    add_common_workspace_argument(status_parser)
    status_parser.add_argument(
        "--session-name",
        default=None,
        help="已有采图会话名，未指定时自动选择最近修改的 captures 子目录",
    )
    status_parser.add_argument(
        "--labels",
        nargs="+",
        default=None,
        help="只统计指定标签，默认统计 raw/ 下已有标签目录",
    )
    status_parser.set_defaults(func=command_status)

    full_parser = subparsers.add_parser("full", help="采图 -> 整理 -> 训练 -> NCNN 导出")
    add_common_workspace_argument(full_parser)
    full_parser.add_argument("--session-name", default=None, help="会话名，默认自动时间戳")
    full_parser.add_argument("--remote-ip", required=True, help="板端 IP")
    full_parser.add_argument("--remote-user", default=REMOTE_USER_DEFAULT, help="板端 SSH 用户名")
    full_parser.add_argument("--remote-path", default=REMOTE_PATH_DEFAULT, help="板端程序目录")
    full_parser.add_argument(
        "--remote-capture-root",
        default=CAPTURE_ROOT_REMOTE_DEFAULT,
        help=f"板端样本保存根目录，默认: {CAPTURE_ROOT_REMOTE_DEFAULT}",
    )
    full_parser.add_argument(
        "--program-name",
        default=PROJECT_DIR.name,
        help=f"板端可执行文件名，默认: {PROJECT_DIR.name}",
    )
    full_parser.add_argument(
        "--labels",
        nargs="+",
        default=list(LABELS_DEFAULT),
        help="按顺序分段采集的类别列表",
    )
    full_parser.add_argument("--per-label-max", type=int, default=120, help="每类采图上限")
    full_parser.add_argument("--capture-step", type=int, default=1, help="每 N 次检测保存一张")
    full_parser.add_argument("--capture-interval-ms", type=int, default=250, help="保存最小时间间隔")
    full_parser.add_argument("--crop-bottom-rows", type=int, default=65, help="底部裁切行数")
    full_parser.add_argument("--model-prefix", default="tiny_classifier_fp32", help="导出模型前缀")
    full_parser.add_argument(
        "--with-viewer",
        action="store_true",
        help="采图时保持上位机 UDP viewer 画面发送",
    )
    full_parser.add_argument(
        "--viewer-ip",
        default=VIEWER_IP_DEFAULT,
        help=f"上位机 viewer 的电脑 IP，默认: {VIEWER_IP_DEFAULT}",
    )
    full_parser.add_argument(
        "--viewer-port",
        type=int,
        default=VIEWER_PORT_DEFAULT,
        help=f"上位机 viewer 的 UDP 端口，默认: {VIEWER_PORT_DEFAULT}",
    )
    full_parser.add_argument("--prepare-board", action="store_true", help="开始前先 build+upload")
    full_parser.add_argument("--auto-exposure", action="store_true", help="采图时启用自动曝光")
    full_parser.add_argument("--manual-exposure", type=int, default=120, help="采图手动曝光值")
    full_parser.add_argument("--train-ratio", type=float, default=0.7, help="训练集比例")
    full_parser.add_argument("--val-ratio", type=float, default=0.15, help="验证集比例")
    full_parser.add_argument("--test-ratio", type=float, default=0.15, help="测试集比例")
    full_parser.add_argument("--seed", type=int, default=20260423, help="随机种子")
    full_parser.add_argument("--min-images-per-label", type=int, default=30, help="每类最少图片数")
    full_parser.add_argument("--force-dataset", action="store_true", help="覆盖已有 dataset 目录")
    full_parser.add_argument("--epochs", type=int, default=40, help="训练轮数")
    full_parser.add_argument("--batch-size", type=int, default=32, help="batch size")
    full_parser.add_argument("--learning-rate", type=float, default=1e-3, help="学习率")
    full_parser.add_argument("--weight-decay", type=float, default=1e-4, help="权重衰减")
    full_parser.add_argument("--image-size", type=int, default=IMAGE_SIZE_DEFAULT, help="输入尺寸")
    full_parser.add_argument("--num-workers", type=int, default=2, help="DataLoader worker 数")
    full_parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="训练设备",
    )
    full_parser.add_argument(
        "--export-output-dir",
        default=str(MODEL_DIR),
        help=f"导出目录，默认直接覆盖工程 model/: {MODEL_DIR}",
    )
    full_parser.set_defaults(func=command_full)

    args = parser.parse_args()
    if args.command in {"capture", "full"} and args.session_name is None:
        args.session_name = infer_session_name(args.session_name)

    try:
        args.func(args)
        return 0
    except KeyboardInterrupt:
        print_warn("用户中断")
        return 130
    except Exception as exc:  # noqa: BLE001
        print_warn(str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
