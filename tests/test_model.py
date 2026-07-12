import pytest
import torch

from su2diffusion.model import SU2Denoiser, TargetConditionedCircuitDenoiser


def test_unconditional_denoiser_accepts_no_labels():
    model = SU2Denoiser(T=4, hidden=8)
    q = torch.randn(3, 4)
    t_idx = torch.ones(3, dtype=torch.long)

    actual = model(q, t_idx)

    assert actual.shape == (3, 3)


def test_conditional_denoiser_requires_labels():
    model = SU2Denoiser(T=4, hidden=8, num_labels=7, label_dim=4)
    q = torch.randn(3, 4)
    t_idx = torch.ones(3, dtype=torch.long)

    with pytest.raises(ValueError, match="requires labels"):
        model(q, t_idx)


def test_conditional_denoiser_accepts_labels():
    model = SU2Denoiser(T=4, hidden=8, num_labels=7, label_dim=4)
    q = torch.randn(3, 4)
    t_idx = torch.ones(3, dtype=torch.long)
    labels = torch.tensor([0, 1, 2])

    actual = model(q, t_idx, labels=labels)

    assert actual.shape == (3, 3)


def _target_conditioned_inputs(n_slots=6, target_dim=8, batch=5):
    q_stack = torch.nn.functional.normalize(torch.randn(batch, n_slots, 4), dim=-1)
    t_idx = torch.randint(1, 5, (batch,))
    target_features = torch.randn(batch, target_dim)
    return q_stack, t_idx, target_features


def test_target_conditioned_denoiser_cond_mask_none_matches_all_true():
    torch.manual_seed(0)
    model = TargetConditionedCircuitDenoiser(T=4, n_slots=6, target_dim=8, hidden=16)
    q_stack, t_idx, target_features = _target_conditioned_inputs()

    default = model(q_stack, t_idx, target_features)
    all_true = model(q_stack, t_idx, target_features, cond_mask=torch.ones(5, dtype=torch.bool))

    assert torch.equal(default, all_true)


def test_target_conditioned_denoiser_null_embedding_changes_output():
    torch.manual_seed(0)
    model = TargetConditionedCircuitDenoiser(T=4, n_slots=6, target_dim=8, hidden=16)
    q_stack, t_idx, target_features = _target_conditioned_inputs()

    conditional = model(q_stack, t_idx, target_features, cond_mask=torch.ones(5, dtype=torch.bool))
    unconditional = model(q_stack, t_idx, target_features, cond_mask=torch.zeros(5, dtype=torch.bool))

    assert not torch.allclose(conditional, unconditional)


def test_target_conditioned_denoiser_cond_mask_selects_per_sample():
    torch.manual_seed(0)
    model = TargetConditionedCircuitDenoiser(T=4, n_slots=6, target_dim=8, hidden=16)
    q_stack, t_idx, target_features = _target_conditioned_inputs()
    mask = torch.tensor([True, False, True, False, True])

    mixed = model(q_stack, t_idx, target_features, cond_mask=mask)
    all_true = model(q_stack, t_idx, target_features, cond_mask=torch.ones(5, dtype=torch.bool))
    all_false = model(q_stack, t_idx, target_features, cond_mask=torch.zeros(5, dtype=torch.bool))

    assert torch.equal(mixed[mask], all_true[mask])
    assert torch.equal(mixed[~mask], all_false[~mask])


def test_target_conditioned_denoiser_rejects_wrong_cond_mask_shape():
    model = TargetConditionedCircuitDenoiser(T=4, n_slots=6, target_dim=8, hidden=16)
    q_stack, t_idx, target_features = _target_conditioned_inputs()

    with pytest.raises(ValueError, match="cond_mask"):
        model(q_stack, t_idx, target_features, cond_mask=torch.ones(3, dtype=torch.bool))
