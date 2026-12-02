"""Model architecture, upstream state_dict compatibility, and Complementary Dropout tests."""

from __future__ import annotations

import torch

from evigeo.models.evigeo_dpt import EviGeoDPT, MODEL_CONFIGS
from model.semseg.dpt import DPT as UpstreamDPT


def test_state_dict_parity_with_upstream_dpt() -> None:
    spec = MODEL_CONFIGS["small"]
    upstream = UpstreamDPT(
        encoder_size="small",
        nclass=19,
        features=int(spec["features"]),
        out_channels=list(spec["out_channels"]),
    )
    ours = EviGeoDPT(
        encoder_size="small",
        nclass=19,
        features=int(spec["features"]),
        out_channels=list(spec["out_channels"]),
        enable_evi_head=False,
    )
    assert set(upstream.state_dict().keys()) == set(ours.state_dict().keys())

    # Verify bitwise forward equivalence in eval mode when loaded with identical weights
    ours.load_state_dict(upstream.state_dict(), strict=True)
    upstream.eval()
    ours.eval()
    x = torch.randn(1, 3, 112, 112)
    with torch.no_grad():
        y_up = upstream(x)
        y_ours = ours(x)
    assert y_up.shape == (1, 19, 112, 112)
    assert torch.allclose(y_up, y_ours, atol=1e-5)


def test_comp_drop_microbatch_invariance_and_complementarity() -> None:
    spec = MODEL_CONFIGS["small"]
    net = EviGeoDPT(
        encoder_size="small",
        nclass=19,
        features=int(spec["features"]),
        out_channels=list(spec["out_channels"]),
        comp_drop_mode="independent_bernoulli",
        comp_drop_prob=0.5,
        enable_evi_head=True,
    )
    # Test B_u = 1 (total cat batch = 2), where upstream `int(1 * 0.5) == 0` had a 100% drop bug!
    fake_feat = (torch.ones(2, 16, 384),)
    kept_trials = 0
    n_trials = 200
    torch.manual_seed(42)
    for _ in range(n_trials):
        out_f = net._apply_complementary_dropout(fake_feat)[0]
        f1, f2 = out_f[0, 0], out_f[1, 0]
        # Sum of complementary masks is ALWAYS identically 2.0 across every channel!
        assert torch.allclose(f1 + f2, torch.full_like(f1, 2.0))
        if torch.allclose(f1, torch.ones_like(f1)):
            kept_trials += 1

    # With p=0.5 over 200 trials, kept_trials should be cleanly around 100 (never 0!)
    assert 65 <= kept_trials <= 135, f"Expected ~50% untouched samples at B_u=1, got {kept_trials}/200"


def test_unused_mask_token_frozen_and_valid_gradients() -> None:
    spec = MODEL_CONFIGS["small"]
    net = EviGeoDPT(
        encoder_size="small",
        nclass=19,
        features=int(spec["features"]),
        out_channels=list(spec["out_channels"]),
        enable_evi_head=True,
        freeze_unused_mask_token=True,
    )
    assert net.backbone.mask_token.requires_grad is False

    x = torch.randn(2, 3, 112, 112)
    logits, alpha = net(x, return_evi=True)
    assert logits.shape == (2, 19, 112, 112)
    assert alpha is not None and alpha.shape == (2, 19, 112, 112)
    assert bool((alpha >= 1.0).all().item())

    loss = logits.mean() + alpha.mean()
    loss.backward()

    missing_grads = [n for n, p in net.named_parameters() if p.requires_grad and p.grad is None]
    assert len(missing_grads) == 0, f"Trainable parameters received None gradient: {missing_grads}"
