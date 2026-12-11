"""Core cluster–evolve–broadcast block from SCDL-Net."""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn.functional as F
from torch import nn


__all__ = ["SCDLBlock"]


class SpatialSoftCluster(nn.Module):
    """Aggregate group-specific features around shared multigrid spatial anchors."""

    def __init__(
        self,
        embed_dim: int,
        grids: Iterable[int] = (2, 3),
        temperature: float = 0.20,
        spatial_bias: float = 1.0,
    ) -> None:
        super().__init__()
        self.grids = tuple(int(g) for g in grids)
        if not self.grids or min(self.grids) < 1:
            raise ValueError("cluster grids must contain positive integers")
        self.num_clusters = sum(g * g for g in self.grids)
        self.temperature = float(temperature)
        self.spatial_bias = float(spatial_bias)
        self.query = nn.Linear(embed_dim, embed_dim, bias=False)
        self.key = nn.Linear(embed_dim, embed_dim, bias=False)
        self.value = nn.Linear(embed_dim, embed_dim, bias=False)
        self.mix_query = nn.Linear(embed_dim, embed_dim, bias=False)
        self.mix_key = nn.Linear(embed_dim, embed_dim, bias=False)
        self.mix_value = nn.Linear(embed_dim, embed_dim, bias=False)
        self.mix_out = nn.Linear(embed_dim, embed_dim, bias=False)
        self.norm = nn.LayerNorm(embed_dim)

    @staticmethod
    def _pixel_coordinates(height: int, width: int, device: torch.device) -> torch.Tensor:
        y = torch.linspace(-1.0, 1.0, height, device=device)
        x = torch.linspace(-1.0, 1.0, width, device=device)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        return torch.stack((yy, xx), dim=-1).reshape(height * width, 2)

    def _prototype_coordinates(self, device: torch.device) -> torch.Tensor:
        coordinates = []
        for grid in self.grids:
            axis = (torch.arange(grid, device=device, dtype=torch.float32) + 0.5) * (2.0 / grid) - 1.0
            yy, xx = torch.meshgrid(axis, axis, indexing="ij")
            coordinates.append(torch.stack((yy, xx), dim=-1).reshape(grid * grid, 2))
        return torch.cat(coordinates, dim=0)

    def _prototypes(self, z: torch.Tensor) -> torch.Tensor:
        n, t, h, w, d = z.shape
        frames = z.permute(0, 1, 4, 2, 3).reshape(n * t, d, h, w)
        proposals = []
        for grid in self.grids:
            pooled = F.adaptive_avg_pool2d(frames, (grid, grid))
            proposals.append(pooled.flatten(2).transpose(1, 2))
        return torch.cat(proposals, dim=1).view(n, t, self.num_clusters, d)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n, t, h, w, d = z.shape
        pixels = z.view(n, t, h * w, d)
        proposals = self._prototypes(z)
        q = F.normalize(self.query(pixels), dim=-1, eps=1e-6)
        k = F.normalize(self.key(proposals), dim=-1, eps=1e-6)
        similarity = torch.einsum("ntsd,ntkd->ntsk", q, k) / max(self.temperature, 1e-4)

        pixel_coordinates = self._pixel_coordinates(h, w, z.device)
        prototype_coordinates = self._prototype_coordinates(z.device)
        distance2 = (pixel_coordinates[:, None, :] - prototype_coordinates[None, :, :]).square().sum(dim=-1)
        assignments = torch.softmax(
            similarity - self.spatial_bias * distance2[None, None], dim=-1
        )

        mass = assignments.sum(dim=2).clamp_min(1e-6)
        values = self.value(pixels)
        regions = torch.einsum("ntsk,ntsd->ntkd", assignments, values) / mass.unsqueeze(-1)

        mq = F.normalize(self.mix_query(regions), dim=-1, eps=1e-6)
        mk = F.normalize(self.mix_key(regions), dim=-1, eps=1e-6)
        region_logits = torch.einsum("ntkd,ntjd->ntkj", mq, mk) / math.sqrt(d)
        region_distance2 = (
            prototype_coordinates[:, None, :] - prototype_coordinates[None, :, :]
        ).square().sum(dim=-1)
        region_weights = torch.softmax(region_logits - 0.25 * region_distance2[None, None], dim=-1)
        mixed = torch.einsum("ntkj,ntjd->ntkd", region_weights, self.mix_value(regions))
        regions = self.norm(regions + self.mix_out(mixed))

        return regions, assignments


class DifferentialConditionedLiquidCell(nn.Module):
    """Stable closed-form fast/slow liquid dynamics controlled by spectral differences."""

    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.fast_range = (0.5, 4.0)
        self.slow_range = (4.0, 32.0)
        controller_dim = input_dim * 3 + hidden_dim
        base_dim = input_dim + hidden_dim
        self.controller = nn.Sequential(
            nn.Linear(controller_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.diff_drive = nn.Linear(input_dim * 2, hidden_dim, bias=False)
        self.fast_equilibrium = nn.Linear(base_dim, hidden_dim)
        self.slow_equilibrium = nn.Linear(base_dim, hidden_dim)
        self.fast_tau = nn.Linear(base_dim, hidden_dim)
        self.slow_tau = nn.Linear(base_dim, hidden_dim)
        self.fast_tau_diff = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.slow_tau_diff = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.norm = nn.LayerNorm(hidden_dim)

    @staticmethod
    def spectral_differences(sequence: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        steps = sequence.shape[1]
        d1 = torch.zeros_like(sequence)
        d4 = torch.zeros_like(sequence)
        if steps > 1:
            delta = (positions[1:] - positions[:-1]).clamp_min(1e-6)
            d1[:, 1:] = (sequence[:, 1:] - sequence[:, :-1]) / delta[None, :, None]
        if steps > 4:
            delta4 = (positions[4:] - positions[:-4]).clamp_min(1e-6)
            d4[:, 4:] = (sequence[:, 4:] - sequence[:, :-4]) / delta4[None, :, None]
        return d1, d4

    @staticmethod
    def closed_form_update(
        previous: torch.Tensor,
        equilibrium: torch.Tensor,
        delta: torch.Tensor,
        tau: torch.Tensor,
    ) -> torch.Tensor:
        alpha = torch.exp(-delta.clamp_min(1e-6) / tau.clamp_min(1e-6))
        return alpha * previous + (1.0 - alpha) * equilibrium

    @torch.amp.custom_fwd(device_type="cuda", cast_inputs=torch.float32)
    def forward(self, sequence: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        original_dtype = sequence.dtype
        sequence = sequence.float()
        positions = positions.float()
        d1, d4 = self.spectral_differences(sequence, positions)
        if sequence.shape[1] > 1:
            median_delta = torch.median(positions[1:] - positions[:-1]).clamp_min(1e-6)
            deltas = torch.cat((median_delta.view(1), positions[1:] - positions[:-1]))
        else:
            median_delta = sequence.new_tensor(1.0)
            deltas = median_delta.view(1)

        h_fast = sequence.new_zeros(sequence.shape[0], self.hidden_dim)
        h_slow = sequence.new_zeros(sequence.shape[0], self.hidden_dim)
        outputs = []
        for index in range(sequence.shape[1]):
            h_previous = 0.5 * (h_fast + h_slow)
            controller_input = torch.cat((sequence[:, index], d1[:, index], d4[:, index], h_previous), dim=-1)
            controller = torch.sigmoid(self.controller(controller_input))
            base = torch.cat((sequence[:, index], h_previous), dim=-1)
            fast_equilibrium = self.fast_equilibrium(base)
            slow_equilibrium = self.slow_equilibrium(base)
            diff_drive = self.diff_drive(torch.cat((d1[:, index], d4[:, index]), dim=-1))
            fast_equilibrium = fast_equilibrium + controller * diff_drive
            slow_equilibrium = slow_equilibrium + (1.0 - controller) * diff_drive
            fast_eq = torch.tanh(fast_equilibrium)
            slow_eq = torch.tanh(slow_equilibrium)

            fast_logits = self.fast_tau(base)
            slow_logits = self.slow_tau(base)
            fast_logits = fast_logits + self.fast_tau_diff(controller)
            slow_logits = slow_logits + self.slow_tau_diff(controller)
            tau_fast = median_delta * (
                self.fast_range[0] + (self.fast_range[1] - self.fast_range[0]) * torch.sigmoid(fast_logits)
            )
            tau_slow = median_delta * (
                self.slow_range[0] + (self.slow_range[1] - self.slow_range[0]) * torch.sigmoid(slow_logits)
            )
            h_fast = self.closed_form_update(h_fast, fast_eq, deltas[index], tau_fast)
            h_slow = self.closed_form_update(h_slow, slow_eq, deltas[index], tau_slow)
            state = controller * h_fast + (1.0 - controller) * h_slow
            outputs.append(self.norm(state))

        return torch.stack(outputs, dim=1).to(original_dtype)


class BidirectionalRegionSequence(nn.Module):
    """Evolve each anchor's spectral trajectory with a shared cell in both directions."""

    def __init__(self, embed_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.liquid = DifferentialConditionedLiquidCell(embed_dim, hidden_dim)
        self.output = nn.Sequential(nn.Linear(hidden_dim * 2, embed_dim), nn.Dropout(dropout))
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, regions: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        n, t, k, d = regions.shape
        sequence = regions.permute(0, 2, 1, 3).reshape(n * k, t, d)
        forward = self.liquid(sequence, positions)
        reverse_positions = positions[-1] - positions.flip(0)
        backward = self.liquid(sequence.flip(1), reverse_positions)
        states = torch.cat((forward, backward.flip(1)), dim=-1)
        states = self.norm(sequence + self.output(states))
        return states.view(n, k, t, d).permute(0, 2, 1, 3).contiguous()


class SCDLBlock(nn.Module):
    """Refine embedded HSI features shaped [batch, groups, height, width, channels]."""

    def __init__(
        self,
        embed_dim: int = 64,
        liquid_hidden: int = 64,
        cluster_grids: Iterable[int] = (2, 3),
        cluster_temperature: float = 0.20,
        spatial_bias: float = 1.0,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.cluster = SpatialSoftCluster(
            embed_dim, grids=cluster_grids, temperature=cluster_temperature, spatial_bias=spatial_bias
        )
        self.sequence = BidirectionalRegionSequence(embed_dim, liquid_hidden, dropout)
        self.broadcast = nn.Linear(embed_dim, embed_dim, bias=False)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, z: torch.Tensor, positions: torch.Tensor | None = None) -> torch.Tensor:
        if z.ndim != 5 or z.shape[-1] != self.embed_dim or any(size == 0 for size in z.shape):
            raise ValueError(f"Expected nonempty [N, T, H, W, {self.embed_dim}] features.")
        n, t, h, w, d = z.shape
        if positions is None:
            positions = torch.linspace(0.0, 1.0, t, device=z.device, dtype=torch.float32)
        else:
            positions = positions.to(device=z.device, dtype=torch.float32)
            if positions.shape != (t,) or not torch.isfinite(positions).all():
                raise ValueError("Provide one finite normalized coordinate per spectral group.")
            if torch.any(positions[1:] <= positions[:-1]):
                raise ValueError("Spectral group coordinates must be strictly increasing.")

        z = z.contiguous()
        regions, assignments = self.cluster(z)
        states = self.sequence(regions, positions)
        # Use the same location-to-anchor weights to broadcast states back to pixels.
        context = torch.einsum("ntsk,ntkd->ntsd", assignments, states)
        pixels = z.view(n, t, h * w, d)
        pixels = self.norm1(pixels + self.broadcast(context))
        pixels = self.norm2(pixels + self.ffn(pixels))
        return pixels.view(n, t, h, w, d)
