import torch

from su2diffusion.diffusion import DiffusionSchedule
from su2diffusion.train import TrainConfig, train_heat_kernel_model


def test_train_heat_kernel_model_runs_and_loss_is_finite():
    schedule = DiffusionSchedule(T=10, beta_start=1e-4, beta_end=0.01)
    train_config = TrainConfig(batch_size=32, num_steps=5, hidden=16, n_terms=16)

    model, losses = train_heat_kernel_model(
        train_config=train_config,
        schedule=schedule,
        device="cpu",
        show_progress=False,
    )

    assert len(losses) == 5
    assert all(torch.isfinite(torch.tensor(loss)) for loss in losses)
    assert all(loss >= 0.0 for loss in losses)


def test_train_heat_kernel_model_reweighted_loss_beats_zero_baseline():
    # score-scale reweighting normalizes the per-timestep target to ~unit variance, so a
    # model that has learned nothing (eps_pred == 0) should land near loss == 1; a trained
    # model should end up clearly below that trivial baseline.
    torch.manual_seed(0)
    schedule = DiffusionSchedule(T=10, beta_start=1e-4, beta_end=0.01)
    train_config = TrainConfig(batch_size=256, num_steps=200, hidden=32, n_terms=16, lr=3e-3)

    _, losses = train_heat_kernel_model(
        train_config=train_config,
        schedule=schedule,
        device="cpu",
        show_progress=False,
    )

    late_mean = sum(losses[-20:]) / 20
    assert late_mean < 0.9
