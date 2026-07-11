import math

import torch

from su2diffusion.diffusion import (
    DiffusionSchedule,
    brownian_forward_heat_target,
    heat_epsilon_target,
)
from su2diffusion.heat_kernel_table import SU2HeatKernelTable
from su2diffusion.quaternion import q_exp, q_mul, q_normalize, sample_haar, su2_distance


def _legacy_forward(q0, t_idx, schedule, n_terms=32):
    """Reference implementation: the original O(T) Brownian-product loop."""
    betas, _, _ = schedule.tensors(q0.device)
    qt = q0.clone()
    for s in range(schedule.T):
        active = t_idx > s
        if active.any():
            n_active = active.sum().item()
            x = torch.randn(n_active, 3, device=q0.device)
            inc = q_exp(torch.sqrt(betas[s]) * x)
            qt[active] = q_mul(qt[active], inc)
    qt = q_normalize(qt)
    eps_target = heat_epsilon_target(q0, qt, t_idx, schedule=schedule, n_terms=n_terms)
    return qt, eps_target


def test_table_build_shapes_and_finiteness():
    schedule = DiffusionSchedule(T=12, beta_start=1e-4, beta_end=0.01)
    table = SU2HeatKernelTable.build(
        schedule, device="cpu", n_particles=2000, num_quantiles=256, n_terms=32
    )

    assert table.theta_quantiles.shape == (12, 256)
    assert table.quantile_grid.shape == (256,)
    assert table.score_scale.shape == (12,)
    assert torch.isfinite(table.theta_quantiles).all()
    assert torch.isfinite(table.score_scale).all()
    assert (table.score_scale > 0).all()
    assert (table.theta_quantiles >= 0.0).all()
    assert (table.theta_quantiles <= math.pi + 1e-4).all()


def test_sample_theta_is_nondecreasing_in_timestep_on_average():
    schedule = DiffusionSchedule(T=20, beta_start=1e-4, beta_end=0.01)
    table = SU2HeatKernelTable.build(
        schedule, device="cpu", n_particles=4000, num_quantiles=512, n_terms=32
    )

    torch.manual_seed(0)
    n = 4000
    early = table.sample_theta(torch.full((n,), 2, dtype=torch.long))
    late = table.sample_theta(torch.full((n,), 20, dtype=torch.long))

    assert early.mean().item() < late.mean().item()


def test_brownian_forward_heat_target_matches_legacy_loop_statistically():
    torch.manual_seed(0)
    schedule = DiffusionSchedule(T=30, beta_start=1e-4, beta_end=0.01)
    table = SU2HeatKernelTable.build(
        schedule, device="cpu", n_particles=20_000, num_quantiles=1024, n_terms=32, seed=1
    )

    n = 8000
    q0 = sample_haar(n)

    for step in (2, 15, 30):
        t_idx = torch.full((n,), step, dtype=torch.long)
        qt_new, eps_new = brownian_forward_heat_target(q0, t_idx, schedule, n_terms=32, table=table)
        qt_old, eps_old = _legacy_forward(q0, t_idx, schedule, n_terms=32)

        assert torch.allclose(qt_new.norm(dim=-1), torch.ones(n), atol=1e-4)

        dist_new = su2_distance(q0, qt_new)
        dist_old = su2_distance(q0, qt_old)
        assert abs(dist_new.mean().item() - dist_old.mean().item()) < 0.05
        assert abs(eps_new.norm(dim=-1).mean().item() - eps_old.norm(dim=-1).mean().item()) < 0.1


def test_table_disk_cache_round_trips(tmp_path):
    schedule = DiffusionSchedule(T=10, beta_start=1e-4, beta_end=0.01)
    built = SU2HeatKernelTable.build(
        schedule,
        device="cpu",
        n_particles=1000,
        num_quantiles=128,
        n_terms=16,
        seed=42,
        cache_dir=tmp_path,
    )
    cached_files = list(tmp_path.glob("*.npz"))
    assert len(cached_files) == 1

    # Bypass the in-process memo so this actually exercises the on-disk load path,
    # not just the (separately tested) in-memory cache.
    SU2HeatKernelTable.clear_cache()
    loaded = SU2HeatKernelTable.build(
        schedule,
        device="cpu",
        n_particles=1000,
        num_quantiles=128,
        n_terms=16,
        seed=42,
        cache_dir=tmp_path,
    )
    assert torch.equal(built.theta_quantiles, loaded.theta_quantiles)
    assert torch.equal(built.score_scale, loaded.score_scale)


def test_build_memoizes_in_process_for_repeated_calls():
    # A multi-seed sweep calling a train_*/evaluate_* helper once per seed builds the
    # table with identical parameters every time; repeated calls should reuse it rather
    # than repeating the particle simulation.
    SU2HeatKernelTable.clear_cache()
    schedule = DiffusionSchedule(T=6, beta_start=1e-4, beta_end=0.01)

    first = SU2HeatKernelTable.build(schedule, device="cpu", n_particles=500, num_quantiles=64, n_terms=8)
    second = SU2HeatKernelTable.build(schedule, device="cpu", n_particles=500, num_quantiles=64, n_terms=8)
    assert first is second

    third = SU2HeatKernelTable.build(
        schedule, device="cpu", n_particles=500, num_quantiles=64, n_terms=8, overwrite_cache=True
    )
    assert third is not first

    SU2HeatKernelTable.clear_cache()
    fourth = SU2HeatKernelTable.build(schedule, device="cpu", n_particles=500, num_quantiles=64, n_terms=8)
    assert fourth is not first
    assert fourth is not third


def test_get_score_scale_indexes_by_timestep():
    schedule = DiffusionSchedule(T=8, beta_start=1e-4, beta_end=0.01)
    table = SU2HeatKernelTable.build(
        schedule, device="cpu", n_particles=1000, num_quantiles=128, n_terms=16
    )

    t_idx = torch.tensor([1, 4, 8], dtype=torch.long)
    scale = table.get_score_scale(t_idx)

    assert scale.shape == (3,)
    assert torch.equal(scale, table.score_scale[t_idx - 1])
