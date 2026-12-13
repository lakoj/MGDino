# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

from pathlib import Path
from typing import Callable, Optional

from .extended import ExtendedVisionDataset


class RecursiveImageFolder(ExtendedVisionDataset):
    """Unlabelled images stored anywhere below a root directory.

    Unlike torchvision.datasets.ImageFolder, this dataset does not require
    class-named subdirectories.  Every supported image is an independent
    self-supervised training sample.
    """

    EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})

    def __init__(
        self,
        *,
        root: str,
        transforms: Optional[Callable] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
    ) -> None:
        super().__init__(
            root=root,
            transforms=transforms,
            transform=transform,
            target_transform=target_transform,
        )
        root_path = Path(root).expanduser().resolve()
        if not root_path.is_dir():
            raise FileNotFoundError(f"ImageFolder root does not exist or is not a directory: {root_path}")

        self._paths = tuple(
            sorted(
                (path for path in root_path.rglob("*") if path.is_file() and path.suffix.lower() in self.EXTENSIONS),
                key=lambda path: path.as_posix(),
            )
        )
        if not self._paths:
            extensions = ", ".join(sorted(self.EXTENSIONS))
            raise RuntimeError(f"No supported images found below {root_path}. Supported extensions: {extensions}")

    def get_image_data(self, index: int) -> bytes:
        return self._paths[index].read_bytes()

    def get_target(self, index: int) -> int:
        # The target is ignored by DINOv3 pretraining, but keeping a stable
        # integer is useful when this dataset is inspected independently.
        return index

    def __len__(self) -> int:
        return len(self._paths)

    @property
    def paths(self) -> tuple[Path, ...]:
        return self._paths
