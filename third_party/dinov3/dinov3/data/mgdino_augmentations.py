# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# MGDino domain-adaptation additions. The surrounding DINOv3 code remains
# governed by the DINOv3 license in this repository.

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


class AdaptiveAppearanceTransfer:
    """Reference-conditioned appearance transfer for normalized local crops.

    Each source crop is paired with a different image from the same local-crop
    batch. Exactly one of appearance, illumination, or sharpness transfer is
    sampled, following Eqs. (2)-(5) of the MGDino paper.
    """

    def __init__(
        self,
        *,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        probability: float = 1.0,
        illumination_kernel_size: int = 15,
        illumination_sigma: float = 3.0,
        sharpness_alpha: float = 1.0,
        sharpness_sigma_max: float = 2.0,
        eps: float = 1.0e-6,
    ):
        if not 0.0 <= probability <= 1.0:
            raise ValueError("TAA probability must be in [0, 1]")
        if illumination_kernel_size < 3 or illumination_kernel_size % 2 == 0:
            raise ValueError("TAA illumination_kernel_size must be an odd integer >= 3")
        if illumination_sigma <= 0 or sharpness_sigma_max <= 0:
            raise ValueError("TAA Gaussian sigmas must be positive")
        self.mean = tuple(float(value) for value in mean)
        self.std = tuple(float(value) for value in std)
        self.probability = float(probability)
        self.illumination_kernel_size = int(illumination_kernel_size)
        self.illumination_sigma = float(illumination_sigma)
        self.sharpness_alpha = float(sharpness_alpha)
        self.sharpness_sigma_max = float(sharpness_sigma_max)
        self.eps = float(eps)

    def _stats(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = image.mean(dim=(-2, -1), keepdim=True)
        std = image.std(dim=(-2, -1), keepdim=True, unbiased=False)
        return mean, std

    def _gaussian_blur(self, image: torch.Tensor, sigma: float) -> torch.Tensor:
        height, width = image.shape[-2:]
        max_kernel = min(height, width)
        if max_kernel % 2 == 0:
            max_kernel -= 1
        kernel_size = min(self.illumination_kernel_size, max_kernel)
        if kernel_size < 3:
            return image
        radius = kernel_size // 2
        coordinates = torch.arange(-radius, radius + 1, device=image.device, dtype=image.dtype)
        kernel_1d = torch.exp(-(coordinates**2) / (2.0 * max(sigma, self.eps) ** 2))
        kernel_1d = kernel_1d / kernel_1d.sum()
        kernel_2d = torch.outer(kernel_1d, kernel_1d)
        kernel = kernel_2d.expand(image.shape[0], 1, kernel_size, kernel_size)
        padded = F.pad(image.unsqueeze(0), (radius, radius, radius, radius), mode="reflect")
        return F.conv2d(padded, kernel, groups=image.shape[0]).squeeze(0)

    def _appearance(self, source: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        source_mean, source_std = self._stats(source)
        reference_mean, reference_std = self._stats(reference)
        return (source - source_mean) / (source_std + self.eps) * reference_std + reference_mean

    def _illumination(self, source: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        source_low = self._gaussian_blur(source, self.illumination_sigma)
        reference_low = self._gaussian_blur(reference, self.illumination_sigma)
        source_high = source - source_low
        return source_high + reference_low

    def _sharpness(self, source: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        source_low = self._gaussian_blur(source, self.illumination_sigma)
        reference_low = self._gaussian_blur(reference, self.illumination_sigma)
        source_high = source - source_low
        reference_high = reference - reference_low
        source_energy = source_high.square().mean()
        reference_energy = reference_high.square().mean()
        discrepancy = (reference_energy - source_energy) / (
            reference_energy + source_energy + self.eps
        )
        if float(discrepancy) >= 0.0:
            return source + self.sharpness_alpha * discrepancy * source_high
        sigma = max(0.1, self.sharpness_sigma_max * abs(float(discrepancy)))
        return self._gaussian_blur(source, sigma)

    def _unnormalize(self, image: torch.Tensor) -> torch.Tensor:
        mean = image.new_tensor(self.mean).view(-1, 1, 1)
        std = image.new_tensor(self.std).view(-1, 1, 1)
        return image * std + mean

    def _normalize(self, image: torch.Tensor) -> torch.Tensor:
        mean = image.new_tensor(self.mean).view(-1, 1, 1)
        std = image.new_tensor(self.std).view(-1, 1, 1)
        return (image - mean) / std

    def _transfer(self, source: torch.Tensor, reference: torch.Tensor, mode: int) -> torch.Tensor:
        source = self._unnormalize(source).clamp(0.0, 1.0)
        reference = self._unnormalize(reference).clamp(0.0, 1.0)
        if mode == 0:
            transferred = self._appearance(source, reference)
        elif mode == 1:
            transferred = self._illumination(source, reference)
        elif mode == 2:
            transferred = self._sharpness(source, reference)
        else:
            raise ValueError(f"Unknown TAA mode: {mode}")
        return self._normalize(transferred.clamp(0.0, 1.0))

    def __call__(
        self,
        crops: torch.Tensor,
        *,
        batch_size: int,
        n_local_crops: int,
    ) -> torch.Tensor:
        if crops.ndim != 4:
            raise ValueError(f"Expected local crops shaped [N,C,H,W], got {tuple(crops.shape)}")
        expected = batch_size * n_local_crops
        if len(crops) != expected:
            raise ValueError(f"Expected {expected} local crops, got {len(crops)}")
        if batch_size < 2 or self.probability == 0.0:
            return crops

        grouped = crops.reshape(n_local_crops, batch_size, *crops.shape[1:])
        output = grouped.clone()
        for crop_index in range(n_local_crops):
            shift = int(torch.randint(1, batch_size, size=()).item())
            references = torch.roll(grouped[crop_index], shifts=shift, dims=0)
            apply_mask = torch.rand(batch_size) < self.probability
            modes = torch.randint(0, 3, size=(batch_size,))
            for sample_index in range(batch_size):
                if bool(apply_mask[sample_index]):
                    output[crop_index, sample_index] = self._transfer(
                        grouped[crop_index, sample_index],
                        references[sample_index],
                        int(modes[sample_index]),
                    )
        return output.flatten(0, 1)


def taa_default_kernel_for_crop(crop_size: int) -> int:
    """Return a safe odd low-pass kernel for unusually small smoke-test crops."""
    maximum = max(3, min(15, int(crop_size) - (1 - int(crop_size) % 2)))
    return maximum if maximum % 2 == 1 else maximum - 1
