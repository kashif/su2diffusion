import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from .quaternion import q_exp, q_inv, q_log, q_mul, q_normalize

if TYPE_CHECKING:
    from .heat_kernel_table import SU2HeatKernelTable


@dataclass(frozen=True)
class DiffusionSchedule:
    T: int = 200
    beta_start: float = 1e-4
    beta_end: float = 0.005
    kind: str = "linear"

    def tensors(self, device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.kind == "linear":
            betas = torch.linspace(self.beta_start, self.beta_end, self.T, device=device)
        elif self.kind == "cosine":
            steps = torch.linspace(0.0, 1.0, self.T + 1, device=device)
            sigma2_end = torch.tensor(self.beta_end * self.T, device=device)
            interp = 1.0 - torch.cos(0.5 * math.pi * steps)
            sigma2_edges = sigma2_end * interp
            betas = (sigma2_edges[1:] - sigma2_edges[:-1]).clamp_min(1e-8)
        else:
            raise ValueError(f"Unknown diffusion schedule kind {self.kind!r}")

        sigma2 = torch.cumsum(betas, dim=0)
        sigmas = torch.sqrt(sigma2)
        return betas, sigma2, sigmas


def su2_heat_kernel_radial_score(
    theta: torch.Tensor,
    sigma2_t: torch.Tensor,
    n_terms: int = 128,
    local_sigma_cutoff: float = 0.20,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute d/dtheta log K_t(theta) for SU(2) ~= S^3."""
    orig_dtype = theta.dtype

    theta = theta.double()
    sigma2_t = sigma2_t.double()

    theta_safe = theta.clamp(min=1e-7, max=math.pi - 1e-7)

    sin_th = torch.sin(theta_safe)
    cos_th = torch.cos(theta_safe)
    local_radial = 1.0 / theta_safe - cos_th / sin_th - theta_safe / sigma2_t.clamp_min(eps)

    small_theta = theta < 1e-4
    local_series = (
        theta / 3.0
        + theta**3 / 45.0
        + 2.0 * theta**5 / 945.0
        - theta / sigma2_t.clamp_min(eps)
    )
    local_radial = torch.where(small_theta, local_series, local_radial)

    m = torch.arange(1, n_terms + 1, device=theta.device, dtype=torch.float64).view(1, -1)
    th = theta_safe.view(-1, 1)
    s2 = sigma2_t.view(-1, 1)

    exp_factor = torch.exp(-0.5 * (m**2 - 1.0) * s2)
    sin_mth = torch.sin(m * th)
    cos_mth = torch.cos(m * th)
    sin_th_b = torch.sin(th)
    cos_th_b = torch.cos(th)

    ratio = sin_mth / sin_th_b.clamp_min(eps)
    terms = m * exp_factor * ratio
    k_val = terms.sum(dim=1, keepdim=True)

    d_ratio = (m * cos_mth * sin_th_b - sin_mth * cos_th_b) / (sin_th_b**2).clamp_min(eps)
    d_terms = m * exp_factor * d_ratio
    d_k = d_terms.sum(dim=1, keepdim=True)

    spectral_radial = d_k / k_val.clamp_min(eps)
    spectral_ok = torch.isfinite(spectral_radial) & torch.isfinite(k_val) & (k_val > eps)
    use_local = sigma2_t.sqrt() < local_sigma_cutoff

    radial = torch.where(use_local | (~spectral_ok), local_radial, spectral_radial)
    return radial.to(orig_dtype)


def heat_epsilon_target(
    q0: torch.Tensor,
    qt: torch.Tensor,
    t_idx: torch.Tensor,
    schedule: DiffusionSchedule,
    n_terms: int = 128,
) -> torch.Tensor:
    """Heat-kernel-corrected epsilon target."""
    _, sigma2, sigmas = schedule.tensors(q0.device)
    batch_size = q0.shape[0]

    rel = q_mul(q_inv(q0), qt)
    xi = q_log(rel)

    theta = xi.norm(dim=-1, keepdim=True)
    n_hat = xi / theta.clamp_min(1e-8)

    sigma_t = sigmas[t_idx - 1].view(batch_size, 1)
    sigma2_t = sigma2[t_idx - 1].view(batch_size, 1)

    radial_score = su2_heat_kernel_radial_score(theta, sigma2_t, n_terms=n_terms)
    return -sigma_t * radial_score * n_hat


@torch.no_grad()
def brownian_forward_heat_target(
    q0: torch.Tensor,
    t_idx: torch.Tensor,
    schedule: DiffusionSchedule,
    n_terms: int = 128,
    table: "SU2HeatKernelTable | None" = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample the forward marginal directly and return the heat-kernel score target.

    Rather than stepping through all ``schedule.T`` Brownian increments on every
    call, ``theta`` is drawn in one shot from precomputed empirical quantiles of
    the forward marginal at ``t_idx`` (see ``heat_kernel_table.SU2HeatKernelTable``,
    which builds those quantiles by running this same loop once up front over a
    large particle batch), paired with a uniform direction on S^2 -- the
    composition of many independent isotropic increments is itself isotropic, so
    axis and angle are independent. Pass a pre-built ``table`` to avoid rebuilding
    it on every call (e.g. once per training run).
    """
    if table is None:
        from .heat_kernel_table import SU2HeatKernelTable

        table = SU2HeatKernelTable.build(schedule, device=q0.device, n_terms=n_terms)

    theta = table.sample_theta(t_idx).to(q0.dtype)
    direction = torch.randn(q0.shape[0], 3, device=q0.device, dtype=q0.dtype)
    direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    xi = theta.unsqueeze(-1) * direction

    qt = q_normalize(q_mul(q0, q_exp(xi)))
    eps_target = heat_epsilon_target(q0, qt, t_idx, schedule=schedule, n_terms=n_terms)

    return qt, eps_target
