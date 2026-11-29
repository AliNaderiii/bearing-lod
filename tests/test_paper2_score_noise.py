import importlib.util
from pathlib import Path

import torch
import pytest

from phyq.data.noise import add_noise, eval_generator, set_recorded_bank
from phyq.models import build_model
from phyq.models.score import LearnableScore
from phyq.engine.evaluate import predict


def _legacy_module():
    p = Path(__file__).parent / "fixtures" / "noise_legacy_reference.py"
    spec = importlib.util.spec_from_file_location("noise_legacy_reference", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_old_noise_kinds_are_bit_identical_to_frozen_reference():
    old = _legacy_module()
    x = torch.linspace(-1, 1, 2 * 2 * 256).reshape(2, 2, 256)
    bank = torch.sin(torch.arange(4096, dtype=torch.float32) / 17)
    set_recorded_bank(bank)
    old.set_recorded_bank(bank)
    try:
        cases = [(k, "relative", None) for k in ("white", "pink", "impulsive", "impacts", "harmonic", "recorded")]
        for kind, mode, ref in cases:
            seed = eval_generator(812, -6, kind, 4)
            old_seed = eval_generator(812, -6, kind, 4)
            a = old.add_noise(x, -6, kind, mode, ref, gen=old_seed)
            b = add_noise(x, -6, kind, mode, ref, gen=seed)
            assert torch.equal(a, b), kind
    finally:
        set_recorded_bank(None)


def test_gsnr_gaussian_matches_power_normalization_within_three_percent():
    ratios = []
    for i in range(20):
        x = torch.randn(8, 2, 4096)
        g = eval_generator(99, 0, "white", i)
        p = add_noise(x, 0, "white", "relative", gen=g, convention="power") - x
        g = eval_generator(99, 0, "white", i)
        q = add_noise(x, 0, "white", "relative", gen=g, convention="gsnr") - x
        ratios.append((q.square().mean() / p.square().mean()).sqrt().item())
    assert abs(sum(ratios) / len(ratios) - 1.0) < 0.03


def test_predict_logs_achieved_gsnr_and_nonfinite_denominator():
    from torch.utils.data import TensorDataset

    class ZeroClassifier(torch.nn.Module):
        def forward(self, x):
            return torch.zeros(x.shape[0], 2, device=x.device)

    x = torch.randn(24, 1, 1024)
    ds = TensorDataset(x, torch.zeros(len(x), dtype=torch.long))
    _, info = predict(ZeroClassifier(), ds, torch.device("cpu"), batch_size=8, snr=-6,
                      kind="sas1.5", mode="relative", noise_seed=19, snr_convention="gsnr",
                      return_info=True, report_nonfinite=True)
    assert abs(info["achieved_gsnr_db"] + 6) < 0.05
    assert info["nonfinite_windows"] == 0 and info["n_windows"] == 24


def test_parameterized_heavy_tail_noise_is_finite_and_seeded():
    x = torch.randn(4, 2, 1024)
    for kind in ("sas0.8", "sas1.0", "sas1.2", "sas1.5", "sas1.8", "sas2.0",
                 "classa0.01_0.01", "classa0.1_0.01", "classa1.0_0.1",
                 "student1.5", "student3", "student5"):
        a = add_noise(x, -6, kind, "relative", gen=eval_generator(4, -6, kind, 0), convention="gsnr")
        b = add_noise(x, -6, kind, "relative", gen=eval_generator(4, -6, kind, 0), convention="gsnr")
        assert torch.isfinite(a).all(), kind
        assert torch.equal(a, b), kind


def test_infinite_variance_noise_rejects_power_snr():
    x = torch.randn(2, 1, 128)
    for kind in ("sas1.0", "sas1.5", "student1.5"):
        with pytest.raises(ValueError, match="requires convention='gsnr'"):
            add_noise(x, -6, kind, "relative", gen=eval_generator(1, -6, kind, 0))


def test_score_layer_identity_initialization_and_bounded_large_input():
    from phyq.models.score import robust_location_scale
    x = torch.randn(3, 2, 512)
    # signal units (Paper-2 protocol): identity on the bulk at initialisation
    layer = LearnableScore(2, bounded=True, init_k=None)
    assert torch.allclose(layer(x), x, atol=1e-4, rtol=1e-4)
    # dimensionless form: the robustly normalised input
    layer_u = LearnableScore(2, bounded=True, signal_units=False, init_k=None)
    med, s = robust_location_scale(x)
    assert torch.allclose(layer_u(x), (x - med) / s, atol=2e-5, rtol=2e-5)
    # a 1e15 impulse is mapped back into a few robust scales of the window
    xi = torch.randn(1, 1, 2048)
    xi[0, 0, 100] = 1e15
    y = layer(xi)
    assert torch.isfinite(y).all() and y.abs().max() < 1e3
    # default bounded init: g(u) = u / (1 + (u/3)^4), so |x_tilde - med| <= 1.72 s
    g = LearnableScore(1, signal_units=False)
    u = torch.linspace(-50, 50, 2001).view(1, 1, -1)
    med, s = robust_location_scale(u)
    uu = (u - med) / s
    assert torch.allclose(g(u), uu / (1 + (uu / 3) ** 4), atol=1e-5, rtol=1e-4)
    y3 = LearnableScore(1)(xi)
    m3, s3 = robust_location_scale(xi)
    assert ((y3 - m3).abs() <= 1.72 * s3).all()


def test_score_disabled_build_is_bitwise_identical_to_legacy_config():
    cfg0 = {"name": "phyq_paper", "quad": True, "attention": False, "shrink": False,
            "transformer": False, "stats": False, "prefilter": {"enabled": False}}
    cfg1 = {**cfg0, "score": {"enabled": False, "placement": "front", "form": "rational",
                               "deriv_channel": False, "whiten": False}}
    torch.manual_seed(71)
    a = build_model(cfg0, 1, 4, 2048).eval()
    torch.manual_seed(71)
    b = build_model(cfg1, 1, 4, 2048).eval()
    x = torch.randn(2, 1, 2048)
    assert a.state_dict().keys() == b.state_dict().keys()
    assert torch.equal(a(x), b(x))


def test_generic_baseline_can_be_wrapped_by_lsl():
    cfg = {"name": "wdcnn", "score": {"enabled": True, "placement": "front", "form": "rational"}}
    model = build_model(cfg, 1, 4, 2048)
    y = model(torch.randn(2, 1, 2048))
    assert y.shape == (2, 4) and torch.isfinite(y).all()
