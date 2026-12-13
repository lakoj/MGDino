#!/usr/bin/env python3
"""Diagnose real CUDA context access for every physical NVIDIA GPU."""

from __future__ import annotations

import argparse
import os
import stat
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--devices",
        help="Comma-separated physical nvidia-smi indices to test; default: every reported GPU",
    )
    return parser.parse_args()


def query_gpus() -> list[dict[str, str]]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,uuid,pci.bus_id,name,compute_mode,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    gpus = []
    for line in result.stdout.splitlines():
        fields = [field.strip() for field in line.split(",", maxsplit=6)]
        if len(fields) != 7:
            continue
        index, uuid, pci, name, compute_mode, memory_used, utilization = fields
        gpus.append(
            {
                "index": index,
                "uuid": uuid,
                "pci": pci,
                "name": name,
                "compute_mode": compute_mode,
                "memory_used": memory_used,
                "utilization": utilization,
            }
        )
    return gpus


def device_node_status(index: str) -> str:
    path = Path(f"/dev/nvidia{index}")
    if not path.exists():
        return "missing"
    mode = stat.filemode(path.stat().st_mode)
    access = "rw" if os.access(path, os.R_OK | os.W_OK) else "NO-rw"
    return f"{mode}/{access}"


def probe_gpu(uuid: str) -> tuple[bool, str]:
    code = (
        "import json, torch; "
        "torch.cuda.set_device(0); "
        "x=torch.empty(1, device='cuda:0'); "
        "torch.cuda.synchronize(); "
        "p=torch.cuda.get_device_properties(0); "
        "print(json.dumps({'name':p.name,'memory':p.total_memory,'torch_cuda':torch.version.cuda}))"
    )
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = uuid
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode == 0:
        return True, result.stdout.strip()
    lines = [line.strip() for line in (result.stderr or result.stdout).splitlines() if line.strip()]
    useful = [line for line in lines if "CUDA" in line or "cuda" in line or "Error" in line]
    return False, " | ".join((useful or lines)[-3:])


def main() -> int:
    args = parse_args()
    gpus = query_gpus()
    if not gpus:
        raise RuntimeError("nvidia-smi did not report any GPUs")
    requested = None
    if args.devices:
        requested = {item.strip() for item in args.devices.split(",") if item.strip()}
        known = {gpu["index"] for gpu in gpus}
        unknown = requested - known
        if unknown:
            raise ValueError(f"Unknown physical GPU indices: {', '.join(sorted(unknown))}")

    print(f"user={os.environ.get('USER', '<unknown>')}")
    print(f"CUDA_DEVICE_ORDER={os.environ.get('CUDA_DEVICE_ORDER', '<unset>')}")
    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}")
    print(f"NVIDIA_VISIBLE_DEVICES={os.environ.get('NVIDIA_VISIBLE_DEVICES', '<unset>')}")
    print("\nphysical | PCI bus      | /dev access         | memory MiB | util | CUDA context")
    print("-" * 110)
    failures = []
    for gpu in gpus:
        if requested is not None and gpu["index"] not in requested:
            continue
        ok, detail = probe_gpu(gpu["uuid"])
        status = "OK" if ok else "FAIL"
        print(
            f"{gpu['index']:>8} | {gpu['pci']:<12} | {device_node_status(gpu['index']):<19} | "
            f"{gpu['memory_used']:>10} | {gpu['utilization']:>4} | {status}: {detail}"
        )
        if not ok:
            failures.append(gpu["index"])

    if failures:
        print("\nCUDA context failed on physical GPU(s): " + ", ".join(failures))
        print(
            "If /dev access is missing or only scheduler-assigned GPUs work, this is an OS/cgroup allocation issue. "
            "If /dev is rw and nvidia-smi is idle, ask the administrator to inspect NVRM logs and GPU health."
        )
        return 1
    print("\nAll tested GPUs can create CUDA contexts. Multi-GPU torchrun is permitted by the host.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
