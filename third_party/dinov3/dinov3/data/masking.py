# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import math
import random

import numpy as np
import torch
import torch.nn.functional as F


class MaskingGenerator:
    def __init__(
        self,
        input_size,
        num_masking_patches=None,
        min_num_patches=4,
        max_num_patches=None,
        min_aspect=0.3,
        max_aspect=None,
    ):
        if not isinstance(input_size, tuple):
            input_size = (input_size,) * 2
        self.height, self.width = input_size

        self.num_patches = self.height * self.width
        self.num_masking_patches = num_masking_patches

        self.min_num_patches = min_num_patches
        self.max_num_patches = num_masking_patches if max_num_patches is None else max_num_patches

        max_aspect = max_aspect or 1 / min_aspect
        self.log_aspect_ratio = (math.log(min_aspect), math.log(max_aspect))

    def __repr__(self):
        repr_str = "Generator(%d, %d -> [%d ~ %d], max = %d, %.3f ~ %.3f)" % (
            self.height,
            self.width,
            self.min_num_patches,
            self.max_num_patches,
            self.num_masking_patches,
            self.log_aspect_ratio[0],
            self.log_aspect_ratio[1],
        )
        return repr_str

    def get_shape(self):
        return self.height, self.width

    def _mask(self, mask, max_mask_patches):
        delta = 0
        for _ in range(10):
            target_area = random.uniform(self.min_num_patches, max_mask_patches)
            aspect_ratio = math.exp(random.uniform(*self.log_aspect_ratio))
            h = int(round(math.sqrt(target_area * aspect_ratio)))
            w = int(round(math.sqrt(target_area / aspect_ratio)))
            if w < self.width and h < self.height:
                top = random.randint(0, self.height - h)
                left = random.randint(0, self.width - w)

                num_masked = mask[top : top + h, left : left + w].sum()
                # Overlap
                if 0 < h * w - num_masked <= max_mask_patches:
                    for i in range(top, top + h):
                        for j in range(left, left + w):
                            if mask[i, j] == 0:
                                mask[i, j] = 1
                                delta += 1

                if delta > 0:
                    break
        return delta

    def __call__(self, num_masking_patches=0):
        mask = np.zeros(shape=self.get_shape(), dtype=bool)
        mask_count = 0
        while mask_count < num_masking_patches:
            max_mask_patches = num_masking_patches - mask_count
            max_mask_patches = min(max_mask_patches, self.max_num_patches)

            delta = self._mask(mask, max_mask_patches)
            if delta == 0:
                break
            else:
                mask_count += delta

        return self.complete_mask_randomly(mask, num_masking_patches)

    def complete_mask_randomly(self, mask, num_masking_patches):
        shape = mask.shape
        m2 = mask.flatten()
        to_add = np.random.choice(np.where(~m2)[0], size=num_masking_patches - m2.sum(), replace=False)
        m2[to_add] = True
        return m2.reshape(shape)


class BiAxisMaskingGenerator:
    """Image-conditioned longitudinal/transverse token masking.

    A structure tensor estimates the local gland direction. Coherence-weighted
    seeds then grow line segments along the estimated tangent or its orthogonal
    direction. The requested token count is preserved exactly so iBOT loss
    weighting remains comparable with the random-mask baseline.
    """

    def __init__(
        self,
        input_size,
        *,
        coherence_threshold: float = 0.15,
        line_length_min: int = 3,
        line_length_max: int = 9,
        line_width: int = 1,
        longitudinal_fraction: float = 0.5,
        structure_smoothing: int = 5,
    ):
        if not isinstance(input_size, tuple):
            input_size = (input_size,) * 2
        self.height, self.width = (int(input_size[0]), int(input_size[1]))
        if not 0.0 <= coherence_threshold <= 1.0:
            raise ValueError("MBA coherence_threshold must be in [0, 1]")
        if not 0.0 <= longitudinal_fraction <= 1.0:
            raise ValueError("MBA longitudinal_fraction must be in [0, 1]")
        if line_length_min < 1 or line_length_max < line_length_min:
            raise ValueError("MBA line lengths must satisfy 1 <= min <= max")
        if line_width < 1:
            raise ValueError("MBA line_width must be positive")
        if structure_smoothing < 1 or structure_smoothing % 2 == 0:
            raise ValueError("MBA structure_smoothing must be a positive odd integer")
        self.coherence_threshold = float(coherence_threshold)
        self.line_length_min = int(line_length_min)
        self.line_length_max = int(line_length_max)
        self.line_width = int(line_width)
        self.longitudinal_fraction = float(longitudinal_fraction)
        self.structure_smoothing = int(structure_smoothing)

    def get_shape(self):
        return self.height, self.width

    def _orientation_and_coherence(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if image.ndim != 3:
            raise ValueError(f"MBA expected [C,H,W] crop, got {tuple(image.shape)}")
        image = image.detach().float().cpu()
        if image.shape[0] >= 3:
            gray = 0.2989 * image[0] + 0.5870 * image[1] + 0.1140 * image[2]
        else:
            gray = image.mean(dim=0)
        gray = (gray - gray.mean()) / gray.std(unbiased=False).clamp_min(1.0e-6)
        gray = gray[None, None]

        sobel_x = gray.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
        sobel_y = sobel_x.t()
        gradient_x = F.conv2d(gray, sobel_x[None, None], padding=1)
        gradient_y = F.conv2d(gray, sobel_y[None, None], padding=1)
        padding = self.structure_smoothing // 2
        j_xx = F.avg_pool2d(gradient_x.square(), self.structure_smoothing, stride=1, padding=padding)
        j_yy = F.avg_pool2d(gradient_y.square(), self.structure_smoothing, stride=1, padding=padding)
        j_xy = F.avg_pool2d(gradient_x * gradient_y, self.structure_smoothing, stride=1, padding=padding)
        size = (self.height, self.width)
        j_xx = F.interpolate(j_xx, size=size, mode="bilinear", align_corners=False)[0, 0]
        j_yy = F.interpolate(j_yy, size=size, mode="bilinear", align_corners=False)[0, 0]
        j_xy = F.interpolate(j_xy, size=size, mode="bilinear", align_corners=False)[0, 0]

        gradient_angle = 0.5 * torch.atan2(2.0 * j_xy, j_xx - j_yy)
        tangent_angle = gradient_angle + math.pi / 2.0
        coherence = torch.sqrt((j_xx - j_yy).square() + 4.0 * j_xy.square()) / (
            j_xx + j_yy + 1.0e-6
        )
        return tangent_angle, coherence.clamp(0.0, 1.0)

    def _line_candidates(
        self,
        center_y: int,
        center_x: int,
        angle: float,
        length: int,
    ) -> list[tuple[int, int]]:
        direction_y = math.sin(angle)
        direction_x = math.cos(angle)
        normal_y = direction_x
        normal_x = -direction_y
        candidates = []
        half = (length - 1) / 2.0
        width_offsets = range(-(self.line_width // 2), self.line_width - self.line_width // 2)
        for step in range(length):
            distance = step - half
            for width_offset in width_offsets:
                y = round(center_y + distance * direction_y + width_offset * normal_y)
                x = round(center_x + distance * direction_x + width_offset * normal_x)
                if 0 <= y < self.height and 0 <= x < self.width:
                    candidates.append((y, x))
        return list(dict.fromkeys(candidates))

    def __call__(self, image: torch.Tensor, num_masking_patches: int = 0) -> np.ndarray:
        target = max(0, min(int(num_masking_patches), self.height * self.width))
        mask = torch.zeros((self.height, self.width), dtype=torch.bool)
        if target == 0:
            return mask.numpy()

        orientation, coherence = self._orientation_and_coherence(image)
        reliable = coherence >= self.coherence_threshold
        weights = torch.where(reliable, coherence.clamp_min(1.0e-6), torch.zeros_like(coherence))
        if float(weights.sum()) == 0.0:
            weights = torch.ones_like(coherence)

        attempts = 0
        maximum_attempts = max(16, target * 4)
        while int(mask.sum()) < target and attempts < maximum_attempts:
            available_weights = weights.masked_fill(mask, 0.0).flatten()
            if float(available_weights.sum()) == 0.0:
                break
            seed = int(torch.multinomial(available_weights, num_samples=1).item())
            center_y, center_x = divmod(seed, self.width)
            angle = float(orientation[center_y, center_x])
            if float(torch.rand(())) >= self.longitudinal_fraction:
                angle += math.pi / 2.0
            length = int(torch.randint(self.line_length_min, self.line_length_max + 1, size=()).item())
            for y, x in self._line_candidates(center_y, center_x, angle, length):
                mask[y, x] = True
                if int(mask.sum()) == target:
                    break
            attempts += 1

        remaining = target - int(mask.sum())
        if remaining > 0:
            available = (~mask).flatten()
            fill_weights = coherence.flatten().clamp_min(1.0e-6).masked_fill(~available, 0.0)
            indices = torch.multinomial(fill_weights, num_samples=remaining, replacement=False)
            mask.flatten()[indices] = True
        if int(mask.sum()) != target:
            raise RuntimeError(f"MBA generated {int(mask.sum())} tokens, expected {target}")
        return mask.numpy()
