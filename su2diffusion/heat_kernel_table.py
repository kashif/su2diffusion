"""Precomputed lookup table for the SU(2) heat-kernel forward process.

Mirrors the pattern used by bioemu's ``ScoreSO3``/``SO3LookupCache`` (see
``src/bioemu/so3_sde.py`` in the parent bioemu repo): an expensive computation
is done once, optionally cached to disk, and then reused for fast lookups at
every training step instead of being recomputed from scratch each time.

The table is built by running the *existing*, already-correct Brownian-product
loop (see ``diffusion.brownian_forward_heat_target``) once over a large batch
of particles started at the group identity, and recording empirical quantiles
of the rotation angle ``theta`` at every schedule step. Sampling then draws
directly from those precomputed quantiles instead of stepping through the full
``T``-length loop again. Because the quantiles come straight from the original
simulation, this is guaranteed to match its distribution (up to Monte Carlo
error controlled by the particle count), with no separate analytic derivation
of the marginal density required.

``SU2HeatKernelTable.build`` also memoizes in-process (see ``_TABLE_CACHE``): a
multi-seed sweep that calls a train_*/evaluate_* helper once per seed with the
same schedule only pays the particle-simulation cost on the first call.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .diffusion import DiffusionSchedule, su2_heat_kernel_radial_score
from .quaternion import q_exp, q_log, q_mul, q_normalize

# In-process memoization on top of the (optional) on-disk cache: repeated calls with
# the same schedule/build parameters -- e.g. a multi-seed training sweep that calls a
# train_*/evaluate_* helper once per seed -- reuse the already-built table instead of
# repeating the particle simulation every call.
_TABLE_CACHE: dict[tuple, "SU2HeatKernelTable"] = {}
_TABLE_CACHE_LOCK = threading.Lock()
_TABLE_CACHE_MAX_ENTRIES = 32


def _cache_filename(
    schedule: DiffusionSchedule,
    n_particles: int,
    num_quantiles: int,
    n_terms: int,
    seed: int | None,
) -> str:
    return (
        f"su2_heat_kernel_T{schedule.T}_b{schedule.beta_start:.6g}-{schedule.beta_end:.6g}"
        f"_{schedule.kind}_p{n_particles}_q{num_quantiles}_n{n_terms}_s{seed}.npz"
    )


@dataclass
class SU2HeatKernelTable:
    """Precomputed forward-process marginal for a fixed :class:`DiffusionSchedule`.

    ``quantile_grid`` (shared across timesteps) and ``theta_quantiles`` (one row
    per schedule step) define the empirical inverse-CDF of the rotation angle
    ``theta`` produced by the Brownian-product forward process at each step.
    """

    quantile_grid: torch.Tensor
    theta_quantiles: torch.Tensor
    score_scale: torch.Tensor

    @classmethod
    def build(
        cls,
        schedule: DiffusionSchedule,
        device: torch.device | str = "cpu",
        n_particles: int = 300_000,
        num_quantiles: int = 8192,
        n_terms: int = 128,
        seed: int | None = None,
        cache_dir: str | Path | None = None,
        overwrite_cache: bool = False,
    ) -> SU2HeatKernelTable:
        resolved_device = torch.device(device)
        key = (
            schedule,
            resolved_device,
            n_particles,
            num_quantiles,
            n_terms,
            seed,
            str(cache_dir) if cache_dir is not None else None,
        )

        if not overwrite_cache:
            with _TABLE_CACHE_LOCK:
                cached = _TABLE_CACHE.get(key)
            if cached is not None:
                return cached

        table = cls._build_uncached(
            schedule,
            resolved_device,
            n_particles,
            num_quantiles,
            n_terms,
            seed,
            cache_dir,
            overwrite_cache,
        )

        with _TABLE_CACHE_LOCK:
            if key not in _TABLE_CACHE and len(_TABLE_CACHE) >= _TABLE_CACHE_MAX_ENTRIES:
                _TABLE_CACHE.pop(next(iter(_TABLE_CACHE)))
            _TABLE_CACHE[key] = table

        return table

    @classmethod
    def clear_cache(cls) -> None:
        """Drop all in-process memoized tables (does not touch any on-disk cache)."""
        with _TABLE_CACHE_LOCK:
            _TABLE_CACHE.clear()

    @classmethod
    def _build_uncached(
        cls,
        schedule: DiffusionSchedule,
        device: torch.device | str,
        n_particles: int,
        num_quantiles: int,
        n_terms: int,
        seed: int | None,
        cache_dir: str | Path | None,
        overwrite_cache: bool,
    ) -> SU2HeatKernelTable:
        cache_path = None
        if cache_dir is not None:
            cache_path = Path(cache_dir) / _cache_filename(
                schedule, n_particles, num_quantiles, n_terms, seed
            )
            if cache_path.exists() and not overwrite_cache:
                data = np.load(cache_path)
                return cls(
                    quantile_grid=torch.from_numpy(data["quantile_grid"]).to(device),
                    theta_quantiles=torch.from_numpy(data["theta_quantiles"]).to(device),
                    score_scale=torch.from_numpy(data["score_scale"]).to(device),
                )

        betas, sigma2, sigmas = schedule.tensors(device)
        num_steps = schedule.T

        generator = None
        if seed is not None:
            generator = torch.Generator(device=device)
            generator.manual_seed(seed)

        q = torch.zeros(n_particles, 4, device=device)
        q[:, 0] = 1.0  # start at the group identity; the process is bi-invariant

        quantile_grid = torch.linspace(0.0, 1.0, num_quantiles, device=device, dtype=torch.float64)
        quantile_idx = (quantile_grid * (n_particles - 1)).round().long()

        theta_quantiles = torch.empty(num_steps, num_quantiles, device=device, dtype=torch.float64)
        score_scale = torch.empty(num_steps, device=device, dtype=torch.float64)

        with torch.no_grad():
            for s in range(num_steps):
                x = torch.randn(n_particles, 3, device=device, generator=generator)
                inc = q_exp(torch.sqrt(betas[s]) * x)
                q = q_normalize(q_mul(q, inc))

                theta = q_log(q).norm(dim=-1)
                sorted_theta, _ = torch.sort(theta)
                theta_quantiles[s] = sorted_theta[quantile_idx].double()

                radial = su2_heat_kernel_radial_score(
                    theta.view(-1, 1).double(),
                    sigma2[s].double().expand(n_particles).reshape(-1, 1),
                    n_terms=n_terms,
                ).view(-1)
                score_scale[s] = sigmas[s].double() * torch.sqrt(
                    (radial**2).mean().clamp_min(1e-300)
                )

        quantile_grid = quantile_grid.to(torch.float32)
        theta_quantiles = theta_quantiles.to(torch.float32)
        score_scale = score_scale.to(torch.float32)

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                cache_path,
                quantile_grid=quantile_grid.cpu().numpy(),
                theta_quantiles=theta_quantiles.cpu().numpy(),
                score_scale=score_scale.cpu().numpy(),
            )

        return cls(
            quantile_grid=quantile_grid,
            theta_quantiles=theta_quantiles,
            score_scale=score_scale,
        )

    def to(self, device: torch.device | str) -> SU2HeatKernelTable:
        return SU2HeatKernelTable(
            quantile_grid=self.quantile_grid.to(device),
            theta_quantiles=self.theta_quantiles.to(device),
            score_scale=self.score_scale.to(device),
        )

    def sample_theta(
        self,
        t_idx: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw one theta sample per entry of ``t_idx`` (1-indexed schedule steps).

        Linearly interpolates between precomputed empirical quantiles, i.e.
        bootstrap resampling from the simulated forward marginal at that step.
        """
        device = self.theta_quantiles.device
        idx0 = (t_idx - 1).to(device=device, dtype=torch.long)
        rows = self.theta_quantiles.index_select(0, idx0)

        num_quantiles = self.quantile_grid.shape[0]
        u = torch.rand(idx0.shape[0], device=device, generator=generator, dtype=rows.dtype)
        pos = u * (num_quantiles - 1)
        pos_lo = pos.floor().long().clamp(0, num_quantiles - 2)
        frac = (pos - pos_lo).unsqueeze(-1)

        theta_lo = torch.gather(rows, 1, pos_lo.unsqueeze(-1))
        theta_hi = torch.gather(rows, 1, (pos_lo + 1).unsqueeze(-1))
        return (theta_lo + frac * (theta_hi - theta_lo)).squeeze(-1)

    def get_score_scale(self, t_idx: torch.Tensor) -> torch.Tensor:
        """RMS magnitude of the per-component score target at each timestep, for loss reweighting."""
        idx0 = (t_idx - 1).to(device=self.score_scale.device, dtype=torch.long)
        return self.score_scale.index_select(0, idx0)
