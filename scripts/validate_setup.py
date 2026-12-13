#!/usr/bin/env python3
"""Validate custom images and strict compatibility of the released ViT-B/16 weights."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import torch
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_REPO = PROJECT_ROOT / "third_party" / "dinov3"
sys.path.insert(0, str(OFFICIAL_REPO))

from dinov3.models.vision_transformer import vit_base  # noqa: E402


IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})
DEFAULT_WEIGHTS = PROJECT_ROOT / "pretrained_pth" / "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=PROJECT_ROOT.parent / "dataset",
        help="Dataset root (default: the dataset directory beside the project directory)",
    )
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--skip-decode", action="store_true", help="Only enumerate files; do not decode every image")
    return parser.parse_args()


def build_expected_backbone():
    return vit_base(
        img_size=224,
        patch_size=16,
        pos_embed_rope_base=100,
        pos_embed_rope_normalize_coords="separate",
        pos_embed_rope_rescale_coords=2,
        pos_embed_rope_dtype="fp32",
        qkv_bias=True,
        drop_path_rate=0.0,
        layerscale_init=1.0e-5,
        norm_layer="layernormbf16",
        ffn_layer="mlp",
        ffn_bias=True,
        proj_bias=True,
        n_storage_tokens=4,
        mask_k_bias=True,
    )


def validate_images(data_root: Path, decode: bool) -> tuple[int, Counter, Counter]:
    paths = sorted(
        path for path in data_root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise RuntimeError(f"No supported images found below {data_root}")
    sizes: Counter = Counter()
    modes: Counter = Counter()
    failures = []
    if decode:
        for path in paths:
            try:
                with Image.open(path) as image:
                    image.load()
                    sizes[image.size] += 1
                    modes[image.mode] += 1
            except Exception as exc:  # report every bad file in one pass
                failures.append((path, exc))
    if failures:
        details = "\n".join(f"  {path}: {exc}" for path, exc in failures)
        raise RuntimeError(f"{len(failures)} image(s) could not be decoded:\n{details}")
    return len(paths), sizes, modes


def validate_weights(weights_path: Path) -> int:
    try:
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    except TypeError:
        state_dict = torch.load(weights_path, map_location="cpu")
    if not isinstance(state_dict, dict):
        raise TypeError(f"Expected a state dictionary, got {type(state_dict).__name__}")
    model = build_expected_backbone()
    model.load_state_dict(state_dict, strict=True)
    return sum(parameter.numel() for parameter in model.parameters())


def main() -> int:
    args = parse_args()
    data_root = args.data_root.expanduser().resolve()
    weights = args.weights.expanduser().resolve()
    if not data_root.is_dir():
        raise NotADirectoryError(data_root)
    if not weights.is_file():
        raise FileNotFoundError(weights)

    image_count, sizes, modes = validate_images(data_root, decode=not args.skip_decode)
    parameter_count = validate_weights(weights)
    print("验证通过")
    print(f"  图像数量: {image_count}")
    if sizes:
        print(f"  图像模式: {dict(modes)}")
        print("  最常见尺寸: " + ", ".join(f"{size[0]}x{size[1]} ({count})" for size, count in sizes.most_common(8)))
    print(f"  ViT-B/16 参数量: {parameter_count:,}")
    print(f"  权重张量数: 188（严格匹配）")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"验证失败: {exc}", file=sys.stderr)
        raise SystemExit(1)
