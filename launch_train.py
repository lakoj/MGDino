#!/usr/bin/env python3
"""Validated single-node launcher for custom-data DINOv3 ViT-B/16 pretraining."""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote


PROJECT_ROOT = Path(__file__).resolve().parent
OFFICIAL_REPO = PROJECT_ROOT / "third_party" / "dinov3"
TRAIN_SCRIPT = OFFICIAL_REPO / "dinov3" / "train" / "train.py"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "dinov3_vitb16_custom.yaml"
DEFAULT_WEIGHTS = PROJECT_ROOT / "pretrained_pth" / "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Continue DINOv3 ViT-B/16 self-supervised pretraining on a recursive image folder."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=PROJECT_ROOT.parent / "dataset",
        help="Dataset root (default: the dataset directory beside the project directory)",
    )
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "vitb16_custom")
    parser.add_argument("--gpus", type=int, default=None, help="GPU process count; default: all visible GPUs")
    parser.add_argument("--devices", help="Optional CUDA_VISIBLE_DEVICES value, for example 0,1,2,3")
    parser.add_argument("--batch-size-per-gpu", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--checkpoint-every-epochs", type=int, default=5)
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--master-port", type=int, default=29500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile after a stable baseline run")
    parser.add_argument(
        "--fresh-start",
        action="store_true",
        help="Disable automatic resume; refuses to reuse an output directory that already contains checkpoints",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate and print the command without starting GPUs")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Additional OmegaConf override; repeat as needed",
    )
    return parser.parse_args()


def resolve_existing(path: Path, label: str) -> Path:
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")
    return path


def count_images(root: Path) -> int:
    return sum(1 for path in root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)


def has_training_checkpoint(output_dir: Path) -> bool:
    checkpoint_root = output_dir / "ckpt"
    return checkpoint_root.is_dir() and any(
        child.is_dir() and child.name.isdigit() for child in checkpoint_root.iterdir()
    )


def config_path_value(path: Path) -> str:
    # DINOv3's dataset descriptor uses ':' as a separator. Percent encoding
    # keeps Windows drive letters and any literal ':' in a path unambiguous.
    return quote(path.as_posix(), safe="/._-~")


def query_nvidia_gpu_map() -> dict[str, dict[str, str]]:
    """Return nvidia-smi index -> stable UUID/PCI metadata when available."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,pci.bus_id,name",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {}

    gpu_map = {}
    for line in result.stdout.splitlines():
        fields = [field.strip() for field in line.split(",", maxsplit=3)]
        if len(fields) != 4:
            continue
        index, uuid, pci_bus_id, name = fields
        gpu_map[index] = {"index": index, "uuid": uuid, "pci_bus_id": pci_bus_id, "name": name}
    return gpu_map


def configure_visible_devices(devices: str | None) -> tuple[list[str], list[str]]:
    """Make numeric --devices match nvidia-smi by converting indices to UUIDs."""
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    gpu_map = query_nvidia_gpu_map()

    if devices:
        requested = [item.strip() for item in devices.split(",") if item.strip()]
        if not requested:
            raise ValueError("--devices did not contain any device IDs")
        unknown = [item for item in requested if item.isdigit() and item not in gpu_map]
        if gpu_map and unknown:
            raise ValueError(
                f"GPU index/indices not reported by nvidia-smi: {', '.join(unknown)}; "
                f"available indices: {', '.join(gpu_map)}"
            )
        resolved = [gpu_map[item]["uuid"] if item in gpu_map else item for item in requested]
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(resolved)
        labels = []
        for requested_item, resolved_item in zip(requested, resolved):
            metadata = gpu_map.get(requested_item)
            if metadata:
                labels.append(
                    f"physical {requested_item} ({metadata['pci_bus_id']}, {metadata['uuid']}, {metadata['name']})"
                )
            else:
                labels.append(f"requested {requested_item} ({resolved_item})")
        return resolved, labels

    visible = [item.strip() for item in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if item.strip()]
    if visible:
        return visible, [f"CUDA_VISIBLE_DEVICES entry {item}" for item in visible]
    ordered = [gpu_map[key] for key in sorted(gpu_map, key=int)]
    return [item["uuid"] for item in ordered], [
        f"physical {item['index']} ({item['pci_bus_id']}, {item['uuid']}, {item['name']})" for item in ordered
    ]


def preflight_cuda_devices(gpus: int, device_labels: list[str]) -> None:
    """Acquire each CUDA device from a short-lived process before torchrun.

    A subprocess is intentional: on exclusive-process GPUs, keeping a CUDA
    context in this parent launcher would prevent the training worker from
    acquiring that same device.
    """
    probe = (
        "import sys, torch; "
        "index=int(sys.argv[1]); "
        "torch.cuda.set_device(index); "
        "x=torch.empty(1, device=f'cuda:{index}'); "
        "torch.cuda.synchronize(index); "
        "print(torch.cuda.get_device_name(index))"
    )
    failures = []
    names = []
    for local_rank in range(gpus):
        result = subprocess.run(
            [sys.executable, "-c", probe, str(local_rank)],
            cwd=PROJECT_ROOT,
            env=os.environ.copy(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode == 0:
            label = device_labels[local_rank] if local_rank < len(device_labels) else "mapping unknown"
            names.append(f"local cuda:{local_rank} -> {label} = {result.stdout.strip()}")
        else:
            detail = (result.stderr or result.stdout).strip().splitlines()
            label = device_labels[local_rank] if local_rank < len(device_labels) else "mapping unknown"
            failures.append((local_rank, label, detail[-1] if detail else f"exit code {result.returncode}"))
    if failures:
        formatted = "; ".join(
            f"local cuda:{rank} -> {label}: {detail}" for rank, label, detail in failures
        )
        raise RuntimeError(
            "CUDA preflight failed before torchrun. "
            f"Unavailable local device(s): {formatted}. "
            "Check nvidia-smi and CUDA_VISIBLE_DEVICES, request GPUs from the job scheduler, "
            "or select free physical IDs with --devices (for example --devices 2,3)."
        )
    print("  CUDA 预检: " + ", ".join(names))


def main() -> int:
    args = parse_args()
    data_root = resolve_existing(args.data_root, "Dataset directory")
    if not data_root.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {data_root}")
    weights = resolve_existing(args.weights, "Pretrained backbone")
    config = resolve_existing(args.config, "Training config")
    resolve_existing(TRAIN_SCRIPT, "Official DINOv3 training script")

    resolved_devices, device_labels = configure_visible_devices(args.devices)
    if args.devices:
        if args.gpus is None:
            args.gpus = len(resolved_devices)

    import torch

    visible_gpus = torch.cuda.device_count()
    gpus = args.gpus if args.gpus is not None else visible_gpus
    if gpus < 1:
        raise RuntimeError("No GPU process requested. DINOv3 pretraining requires at least one CUDA GPU.")
    if not args.dry_run and (not torch.cuda.is_available() or gpus > visible_gpus):
        raise RuntimeError(f"Requested {gpus} GPU(s), but PyTorch currently sees {visible_gpus} CUDA device(s).")
    if os.name == "nt" and not args.dry_run:
        raise RuntimeError(
            "Official DINOv3 FSDP2 GPU pretraining requires Linux + NCCL. "
            "Native Windows can run validation and --dry-run only; start training from WSL2 or a Linux server."
        )
    if args.batch_size_per_gpu < 1 or args.epochs < 1 or args.checkpoint_every_epochs < 1:
        raise ValueError("Batch size, epochs, and checkpoint interval must all be positive")

    image_count = count_images(data_root)
    if image_count == 0:
        raise RuntimeError(f"No supported images found below {data_root}")
    global_batch_size = args.batch_size_per_gpu * gpus
    steps_per_epoch = max(1, math.ceil(image_count / global_batch_size))
    total_iterations = steps_per_epoch * args.epochs
    checkpoint_period = steps_per_epoch * args.checkpoint_every_epochs

    output_dir = args.output_dir.expanduser().resolve()
    resume_available = has_training_checkpoint(output_dir)
    if args.fresh_start and resume_available:
        raise RuntimeError(
            f"Refusing a fresh start in {output_dir}: it already contains checkpoints. "
            "Choose a new --output-dir or omit --fresh-start to resume."
        )

    train_command = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--config-file",
        str(config),
        "--output-dir",
        str(output_dir),
        "--seed",
        str(args.seed),
    ]
    if args.fresh_start:
        train_command.append("--no-resume")
    train_command.extend(
        [
            f"train.dataset_path=ImageFolder:root={config_path_value(data_root)}",
            f"train.batch_size_per_gpu={args.batch_size_per_gpu}",
            f"train.OFFICIAL_EPOCH_LENGTH={steps_per_epoch}",
            f"train.num_workers={args.num_workers}",
            f"train.compile={'true' if args.compile else 'false'}",
            f"student.pretrained_weights={weights.as_posix()}",
            f"optim.epochs={args.epochs}",
            f"compute_precision.param_dtype={args.precision}",
            f"checkpointing.period={checkpoint_period}",
            f"evaluation.eval_period_iterations={total_iterations}",
            *args.override,
        ]
    )
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={gpus}",
        f"--master_port={args.master_port}",
        "--log-dir",
        str(output_dir / "torchrun_logs"),
        "--tee",
        "3",
        *train_command[1:],
    ]

    mode = "自动恢复" if resume_available and not args.fresh_start else "从预训练 backbone 初始化"
    print("DINOv3 训练计划")
    print(f"  数据: {data_root} ({image_count} 张)")
    print(f"  GPU: {gpus}; 每卡 batch: {args.batch_size_per_gpu}; 全局 batch: {global_batch_size}")
    for local_rank in range(min(gpus, len(device_labels))):
        print(f"    local cuda:{local_rank} -> {device_labels[local_rank]}")
    print(f"  每 epoch: {steps_per_epoch} iter; 总计: {total_iterations} iter")
    print(f"  每 {args.checkpoint_every_epochs} epoch 保存断点; 最多保留 3 个")
    print(f"  输出: {output_dir}")
    print(f"  启动模式: {mode}")

    if args.dry_run:
        print("\n命令参数（每行一个，便于检查）：")
        for item in command:
            print(f"  {item}")
        return 0

    preflight_cuda_devices(gpus, device_labels)
    output_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        value for value in (str(OFFICIAL_REPO), env.get("PYTHONPATH", "")) if value
    )
    env.setdefault("DINOV3_DISTRIBUTED_BACKEND", "auto")
    env.setdefault("TORCH_HOME", str(PROJECT_ROOT / ".cache" / "torch"))
    result = subprocess.run(command, cwd=PROJECT_ROOT, env=env)
    if result.returncode != 0:
        raise RuntimeError(
            f"torchrun failed with exit code {result.returncode}. Full per-rank stdout/stderr is under "
            f"{output_dir / 'torchrun_logs'}; DINOv3 file logs are under {output_dir / 'logs'}."
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, NotADirectoryError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
