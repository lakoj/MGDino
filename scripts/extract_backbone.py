#!/usr/bin/env python3
"""Extract a directly loadable ViT backbone from a consolidated teacher checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_REPO = PROJECT_ROOT / "third_party" / "dinov3"
sys.path.insert(0, str(OFFICIAL_REPO))

from dinov3.checkpointer.checkpointer import _extract_backbone_state_dict  # noqa: E402
from validate_setup import build_expected_backbone  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="A teacher_checkpoint.pth file")
    source.add_argument("--run-dir", type=Path, help="Training output directory; newest teacher checkpoint is selected")
    parser.add_argument("--output", type=Path, help="Output .pth; defaults below the run directory/source directory")
    return parser.parse_args()


def find_checkpoint(run_dir: Path) -> Path:
    candidates = list((run_dir / "eval").glob("*/teacher_checkpoint.pth"))
    if not candidates:
        raise FileNotFoundError(f"No consolidated teacher_checkpoint.pth found below {run_dir / 'eval'}")
    return max(candidates, key=lambda path: path.stat().st_mtime_ns)


def main() -> int:
    args = parse_args()
    checkpoint_path = (
        args.checkpoint.expanduser().resolve()
        if args.checkpoint
        else find_checkpoint(args.run_dir.expanduser().resolve())
    )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    output_path = (
        args.output.expanduser().resolve()
        if args.output
        else checkpoint_path.parents[2] / "dinov3_vitb16_custom_backbone.pth"
    )

    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    backbone_state = _extract_backbone_state_dict(checkpoint)
    build_expected_backbone().load_state_dict(backbone_state, strict=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(backbone_state, output_path)
    print(f"已导出 {len(backbone_state)} 个张量: {output_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"导出失败: {exc}", file=sys.stderr)
        raise SystemExit(1)
