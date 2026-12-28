"""Learned assistants that refine outputs from classical localization experts."""
from __future__ import annotations

import torch
from torch import nn

from .experts import SourceEstimate


class ExpertConditionedMapRefiner(nn.Module):
    """Small residual CNN conditioned on the classical expert identity."""

    def __init__(self, grid_shape: tuple[int, int], expert_names: list[str] | tuple[str, ...], channels: int = 16):
        super().__init__()
        if len(grid_shape) != 2:
            raise ValueError("grid_shape must contain (height, width)")
        if not expert_names:
            raise ValueError("expert_names must contain at least one method name")
        self.grid_shape = (int(grid_shape[0]), int(grid_shape[1]))
        self.expert_names = tuple(expert_names)
        if len(set(self.expert_names)) != len(self.expert_names):
            raise ValueError("duplicate expert_names are not allowed")
        self.expert_to_index = {name: idx for idx, name in enumerate(self.expert_names)}

        in_channels = 1 + len(self.expert_names)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, 1, kernel_size=3, padding=1),
        )
        final_conv = self.net[-1]
        nn.init.zeros_(final_conv.weight)
        nn.init.zeros_(final_conv.bias)

    def _as_batch_image(self, source_map: torch.Tensor) -> torch.Tensor:
        height, width = self.grid_shape
        n_points = height * width
        accepted = (
            f"(N,), (H, W), (B, N), (B, H, W), or (B, 1, H, W) "
            f"with N={n_points} and (H, W)={self.grid_shape}"
        )
        if source_map.ndim == 1 and source_map.shape == (n_points,):
            return source_map.reshape(1, 1, height, width)
        if source_map.ndim == 2:
            if source_map.shape == (height, width):
                return source_map.reshape(1, 1, height, width)
            if source_map.shape[1] == n_points:
                return source_map.reshape(source_map.shape[0], 1, height, width)
        if source_map.ndim == 3 and source_map.shape[1:] == (height, width):
            return source_map.reshape(source_map.shape[0], 1, height, width)
        if source_map.ndim == 4 and source_map.shape[1:] == (1, height, width):
            return source_map
        raise ValueError(f"source_map shape {tuple(source_map.shape)} is invalid; accepted shapes are {accepted}")

    def forward(self, estimate: SourceEstimate) -> SourceEstimate:
        if estimate.source_map is None:
            raise ValueError("estimate.source_map is required")
        if estimate.method not in self.expert_to_index:
            known = ", ".join(self.expert_names)
            raise ValueError(f"unknown expert method {estimate.method!r}; expected one of: {known}")

        source_map = estimate.source_map
        flat_map = self._as_batch_image(source_map)
        one_hot = torch.zeros(
            flat_map.shape[0],
            len(self.expert_names),
            self.grid_shape[0],
            self.grid_shape[1],
            dtype=flat_map.dtype,
            device=flat_map.device,
        )
        one_hot[:, self.expert_to_index[estimate.method], :, :] = 1.0
        residual = self.net(torch.cat([flat_map, one_hot], dim=1))
        refined_map = torch.relu(flat_map + residual).reshape_as(source_map)

        metadata = {
            "family": "learned_assistant",
            "assistant": self.__class__.__name__,
            "base_method": estimate.method,
            "base_metadata": dict(estimate.metadata),
        }
        return SourceEstimate(
            method=f"{estimate.method}+LearnedAssistant",
            source_map=refined_map,
            covariance=estimate.covariance,
            factor=estimate.factor,
            metadata=metadata,
        )


__all__ = ["ExpertConditionedMapRefiner"]
