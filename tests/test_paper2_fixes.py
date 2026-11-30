"""Paper 2, feedback 03: signal-unit LSL front before the stream split (B1), paper-1 training
hyper-parameters (B2), power-convention training/selection (B3), eval_only from config.yaml,
non-finite diagnostics and config parity."""
import copy
import json

import numpy as np
import importlib.util
from pathlib import Path

import pytest
import torch
import yaml

from phyq.data.noise import TrainNoiseAugment, add_noise, eval_generator
from phyq.models import build_model
from phyq.models.score import LearnableScore, robust_location_scale
from phyq.suite import expand

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "configs" / "experiments"

PHYQ_SMALL = {"name": "phyq_paper", "quad": True, "attention": True, "shrink": True, "transformer": False,
              "stats": True, "prefilter": {"enabled": False}}


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _with_score(cfg, placement="front", **kw):
    c = copy.deepcopy(cfg)
    c["score"] = {"enabled": True, "placement": placement, "form": "rational", **kw}
    return c


# ----------------------------------------------------------------------------------------- B1
def test_lsl_front_model_equals_no_lsl_partner_at_initialisation():
    """Structural check with the near-identity init (init_k=None): the signal-unit front has no hidden
    side effects. (placement=all is NOT identity at init even then: hidden maps are strongly peaked, so
    their robust scale is small and the tails exceed the near-identity range; see PREREG section 3.)"""
    torch.manual_seed(5)
    base = build_model(PHYQ_SMALL, 1, 4, 2048).eval()
    torch.manual_seed(5)
    lsl = build_model(_with_score(PHYQ_SMALL, "front", init_k=None), 1, 4, 2048).eval()
    missing, unexpected = lsl.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all("score" in k for k in missing)
    x = torch.randn(3, 1, 2048)
    assert torch.allclose(lsl(x), base(x), atol=1e-4, rtol=1e-4)


def test_lsl_all_is_finite_and_has_one_score_per_further_quadratic_layer():
    from phyq.models.phyq_paper import QuadraticConv1d
    m = build_model(_with_score(PHYQ_SMALL, "all"), 1, 4, 2048)
    quads = [q for q in m.modules() if isinstance(q, QuadraticConv1d)]
    assert m.stem[0].input_score is None and all(q.input_score is not None for q in quads if q is not m.stem[0])
    x = add_noise(torch.randn(4, 1, 2048), -10, "sas1.0", "relative", gen=eval_generator(2, -10, "sas1.0", 0),
                  convention="gsnr")
    m.train()
    loss = m(x).logsumexp(1).mean()
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    assert torch.isfinite(m.eval()(x)).all()


def test_lsl_front_protects_the_statistical_stream_from_extreme_impulses():
    torch.manual_seed(0)
    model = build_model(_with_score(PHYQ_SMALL), 1, 4, 2048).eval()
    seen = {}
    model.stats_scaler.register_forward_hook(lambda m, i, o: seen.__setitem__("feat", i[0].abs().max().item()))
    x = 0.1 * torch.randn(4, 1, 2048)
    xn = add_noise(x, -10, "sas1.0", "absolute", torch.tensor([0.01]), gen=eval_generator(3, -10, "sas1.0", 0),
                   convention="gsnr")
    xn[:, 0, 77] = 1e15                                    # one extreme sample per window
    y = model(xn)
    assert torch.isfinite(y).all()
    assert seen["feat"] < 1e6                              # statistical features computed on the bounded signal


def test_scale_floor_keeps_sparse_maps_bounded():
    x = torch.zeros(2, 3, 1000)
    x[..., :300] = torch.rand(2, 3, 300) + 0.5            # 70 % exact zeros (post-ReLU-like map)
    med, s = robust_location_scale(x)
    assert (s > 1e-3).all()
    assert ((x - med) / s).abs().max() < 50
    y = LearnableScore(3)(x)
    assert torch.isfinite(y).all()
    assert torch.isfinite(LearnableScore(3)(torch.zeros(1, 3, 64))).all()    # all-zero window


def test_baseline_wrapper_is_identity_at_init_and_forwards_aux_loss():
    torch.manual_seed(1)
    base = build_model({"name": "wdcnn"}, 1, 4, 2048).eval()
    wrapped = build_model({"name": "wdcnn", "score": {"enabled": True, "placement": "front", "init_k": None}},
                          1, 4, 2048).eval()
    wrapped.backbone.load_state_dict(base.state_dict())
    x = torch.randn(2, 1, 2048)
    assert torch.allclose(wrapped(x), base(x), atol=1e-4, rtol=1e-4)
    cbd = build_model({"name": "classbd", "physics_loss": False,
                       "score": {"enabled": True, "placement": "front"}}, 1, 4, 2048)
    cbd.train()
    cbd(torch.randn(2, 1, 2048))
    assert cbd.aux_loss is cbd.backbone.aux_loss


def test_deriv_channel_front_runs_and_placement_all_needs_quadratic_layers():
    m = build_model(_with_score(PHYQ_SMALL, deriv_channel=True), 2, 4, 2048).eval()
    assert torch.isfinite(m(torch.randn(2, 2, 2048))).all()
    with pytest.raises(ValueError):
        build_model(_with_score({**PHYQ_SMALL, "quad": False}, "all"), 1, 4, 2048)


# ----------------------------------------------------------------------------------------- B2
EXPECTED = {   # (suite, tag, dataset) -> (epochs, lr), read from the paper-1 config.yaml files
    ("lod_tierA", "phyq_nomed", "cwru"): (80, 0.002), ("lod_tierA", "phyq_nomed", "sdust"): (80, 0.002),
    ("lod_tierA", "phyq_nomed", "ims"): (80, 0.002), ("lod_tierA", "phyq_nomed", "nrel"): (80, 0.002),
    ("lod_tierA", "phyq_nomed", "pu"): (40, 0.002), ("lod_tierA", "phyq_rc_imp", "cwru"): (80, 0.002),
    ("lod_tierA", "phyq_linear", "sdust"): (80, 0.002), ("lod_tierA", "noquad_lsl", "pu"): (40, 0.002),
    ("lod_tierB_wdcnn", "wdcnn", "cwru"): (80, 0.002), ("lod_tierB_wdcnn", "wdcnn", "pu"): (40, 0.002),
    ("lod_tierB_classbd", "classbd", "cwru"): (40, 0.001), ("lod_tierB_classbd", "classbd", "sdust"): (40, 0.001),
    ("lod_tierB_classbd", "classbd", "pu"): (40, 0.002), ("lod_tierB_drsn", "drsn_cw", "cwru"): (80, 0.001),
}


def test_paper2_suites_use_paper1_training_hyperparameters():
    seen = set()
    for suite in ("lod_tierA", "lod_tierB_wdcnn", "lod_tierB_classbd", "lod_tierB_drsn"):
        for r in expand(str(EXP / f"{suite}.yaml")):
            key = (suite, r.model_tag, r.dataset)
            if key in EXPECTED:
                assert (r.cfg["train"]["epochs"], r.cfg["train"]["lr"]) == EXPECTED[key], key
                seen.add(key)
            if r.model_tag.startswith("classbd"):
                assert r.cfg["model"]["physics_loss"] is False
            assert r.cfg["train"]["amp"] is False and r.cfg["save_checkpoint"] is True
            assert r.cfg["cuda_safe"] == 1 and r.exp == "lod"
    assert seen == set(EXPECTED)


def test_suite_sizes():
    n = {s: len(list(expand(str(EXP / f"{s}.yaml")))) for s in
         ("lod_tierA", "lod_tierB_wdcnn", "lod_tierB_classbd", "lod_tierB_drsn", "lod_smoke2", "lod_r3")}
    assert n == {"lod_tierA": 204, "lod_tierB_wdcnn": 36, "lod_tierB_classbd": 36, "lod_tierB_drsn": 12,
                 "lod_smoke2": 10, "lod_r3": 54}


# ----------------------------------------------------------------------------------------- B3
def test_training_and_selection_keep_the_power_convention():
    assert TrainNoiseAugment({"enabled": True}, torch.tensor([1.0])).convention == "power"
    assert TrainNoiseAugment({"enabled": True, "snr_convention": "gsnr"}, None).convention == "gsnr"
    src = (ROOT / "phyq" / "engine" / "trainer.py").read_text(encoding="utf-8")
    assert 'get("eval", {}).get("snr_convention"' not in src
    for f in EXP.glob("lod*.yaml"):
        for r in expand(str(f)):
            assert r.cfg.get("selection", {}).get("snr_convention", "power") == "power", f.name
            want = "gsnr" if f.name == "lod_r3.yaml" else "power"     # R3 trains on infinite-variance families
            assert r.cfg["train"]["noise_aug"].get("snr_convention", "power") == want, f.name
            if f.name == "lod_r3.yaml":
                assert r.cfg["train"]["noise_aug"]["types"] == [r.model_tag.split("_r3_")[1]]


# ----------------------------------------------------------------------------------------- tools
def test_eval_only_accepts_eval_overrides_only(tmp_path):
    eo = _script("eval_only")
    cfg = {"data": {"name": "mock", "window": 2048}, "model": {"name": "wdcnn"}, "eval": {"snrs": [0]}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    got, _ = eo.load_run_config(tmp_path, ["eval.snr_convention=gsnr", "eval.snrs=[0,-6]"])
    assert got["eval"]["snr_convention"] == "gsnr" and got["eval"]["snrs"] == [0, -6]
    with pytest.raises(ValueError):
        eo.load_run_config(tmp_path, ["model.score.enabled=true"])
    with pytest.raises(FileNotFoundError):
        eo.load_run_config(tmp_path / "missing", [])


def test_diagnose_nonfinite_finds_the_first_bad_module():
    dn = _script("diagnose_nonfinite")

    class Blow(torch.nn.Module):
        def forward(self, x):
            return x * 1e30 * 1e30

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.pre = torch.nn.Conv1d(1, 1, 1)
            self.blow = Blow()
            self.head = torch.nn.Linear(64, 2)

        def forward(self, x):
            return self.head(self.blow(self.pre(x)).flatten(1))

    batches = [(0, torch.randn(4, 1, 64))]
    res = dn.diagnose_model(Net(), batches, "white", 0.0, "relative", "power", None, 1)
    assert res["first_nonfinite_module"] == "blow"
    assert res["nonfinite_windows"] == 4 and res["n_windows"] == 4


def test_config_parity_passes_on_identical_paper1_configs_and_fails_on_epoch_change(tmp_path):
    cp = _script("check_config_parity")
    specs = cp.resolved_specs(["lod_tierB_drsn"])
    for (ds, var, tag), cfg in specs.items():
        old = copy.deepcopy(cfg)
        old.pop("save_checkpoint", None)
        old["train"]["amp"] = True                       # allowed difference for non-PhyQ baselines
        old["eval"] = {"noise_types": ["white", "pink", "impulsive"]}
        p = tmp_path / cp.paper1_experiment(tag, ds) / ds / var / cp.PAPER1[tag] / "seed0" / "config.yaml"
        p.parent.mkdir(parents=True)
        p.write_text(yaml.safe_dump(old))
    rep = cp.run(tmp_path, ["lod_tierB_drsn"])
    assert rep["n_fail"] == 0 and rep["n_checked"] == 4
    bad = tmp_path / "main_tuned" / "cwru" / "within_0HP" / "drsn" / "seed0" / "config.yaml"
    old = yaml.safe_load(bad.read_text())
    old["train"]["epochs"] = 40
    bad.write_text(yaml.safe_dump(old))
    rep = cp.run(tmp_path, ["lod_tierB_drsn"])
    assert rep["n_fail"] == 1


def test_config_parity_accepts_cwru_channels_only_when_train_log_confirms_c1(tmp_path):
    cp = _script("check_config_parity")
    specs = cp.resolved_specs(["lod_tierB_drsn"])
    for (ds, var, tag), cfg in specs.items():
        old = copy.deepcopy(cfg)
        old["data"]["channels"] = ["DE", "FE"]           # what the paper-1 config.yaml files state
        old["model"].pop("fusion", None)
        p = tmp_path / cp.paper1_experiment(tag, ds) / ds / var / cp.PAPER1[tag] / "seed0" / "config.yaml"
        p.parent.mkdir(parents=True)
        p.write_text(yaml.safe_dump(old))
    rep = cp.run(tmp_path, ["lod_tierB_drsn"])
    assert rep["n_fail"] == 4                            # no log -> not accepted
    for p in tmp_path.rglob("config.yaml"):
        (p.parent / "train.log").write_text("x | INFO | [data] cwru | chronological | train/val/test = 1/1/1 | C=1 | fs=12000\n")
    rep = cp.run(tmp_path, ["lod_tierB_drsn"])
    assert rep["n_fail"] == 0 and all(r.get("documented") for r in rep["checks"])
    for p in tmp_path.rglob("train.log"):
        p.write_text("[data] cwru | C=2 | fs=12000\n")
    assert cp.run(tmp_path, ["lod_tierB_drsn"])["n_fail"] == 4


def test_lsl_partner_parity_detects_extra_differences():
    cp = _script("check_config_parity")
    specs = cp.resolved_specs(["lod_tierA"])
    a = cp.flatten(specs[("cwru", "within_0HP", "phyq_lsl_front")])
    b = cp.flatten(specs[("cwru", "within_0HP", "phyq_nomed")])
    diff = {k for k in set(a) | set(b) if not k.startswith(("model.score.", "_")) and a.get(k) != b.get(k)}
    assert diff == set()


# ---------------------------------------------------------------- Fix 3: R2 calibration objective
def test_sliced_w2_zero_for_identical_and_positive_for_shift():
    from phyq.engine.calibrate_lsl import sliced_w2
    a = torch.randn(64, 16)
    g = torch.Generator().manual_seed(0)
    assert float(sliced_w2(a, a[torch.randperm(64)], 64, g)) < 1e-10
    assert float(sliced_w2(a, a + 1.0, 64, g)) > 0.1


def test_r2_calibration_moves_only_score_parameters():
    from phyq.engine.calibrate_lsl import calibrate_r2, score_parameters
    torch.manual_seed(0)
    m = build_model(_with_score(PHYQ_SMALL, "front"), 1, 4, 1024)
    before = {k: v.detach().clone() for k, v in m.state_dict().items()}
    names = set(score_parameters(m))
    xh = torch.randn(48, 1, 1024).numpy()
    log = calibrate_r2(m, xh, torch.ones(1), "sas1.0", torch.device("cpu"), steps=4, batch_size=16, n_proj=32)
    after = m.state_dict()
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert changed and changed <= names
    assert log["skipped_nonfinite_steps"] == 0 and log["n_windows"] == 48
    assert all(not p.requires_grad for p in m.parameters())


def test_r2_rejects_models_without_lsl():
    from phyq.engine.calibrate_lsl import score_parameters
    with pytest.raises(ValueError):
        score_parameters(build_model(PHYQ_SMALL, 1, 4, 1024))


def test_healthy_class_index():
    from phyq.engine.calibrate_lsl import healthy_class_index
    assert healthy_class_index(["Normal", "IR007"]) == 0
    assert healthy_class_index(["OR", "Healthy", "IR"]) == 1
    assert healthy_class_index(["NC", "IF0.2"]) == 0
    with pytest.raises(ValueError):
        healthy_class_index(["A", "B"])


# ---------------------------------------------------------------- Fix 6: per-run manifest
def test_run_manifest_covers_every_planned_run_and_hash_is_machine_independent():
    import importlib.util
    spec = importlib.util.spec_from_file_location("mrm", ROOT / "scripts" / "make_run_manifest.py")
    mrm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mrm)
    rows = list(mrm.rows())
    assert len(rows) == 204 + 36 + 36 + 12 + 54
    assert len({(r["suite"], r["dataset"], r["variant"], r["model_tag"], r["seed"]) for r in rows}) == len(rows)
    assert all(r["eval_convention"] == "gsnr" and r["selection_convention"] == "power"
               and r["train_aug_convention"] == ("gsnr" if r["suite"] == "lod_r3" else "power") for r in rows)
    c = {"data": {"name": "x", "root": "D:/a", "cache_dir": "D:/c"}, "paths": {"a": 1}, "train": {"lr": 1}}
    d = {"data": {"name": "x", "root": "/home/u", "cache_dir": "/tmp"}, "paths": {"b": 2}, "train": {"lr": 1}}
    assert mrm.config_hash(c) == mrm.config_hash(d)
    d["train"]["lr"] = 2
    assert mrm.config_hash(c) != mrm.config_hash(d)


# ---------------------------------------------------------------- preregistered analysis
def test_no_decision_metrics_count_nonfinite_windows_as_errors():
    from phyq.engine.metrics import no_decision_metrics, compute_metrics
    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.eye(3)[[0, 0, 1, 1, 2, 2]].astype(float)
    bad = np.array([False, True, False, False, False, True])
    nd = no_decision_metrics(p, y, 3, bad)
    assert compute_metrics(p, y, 3)["macro_f1"] == 100.0
    assert abs(nd["acc_nd"] - 400 / 6) < 1e-9 and nd["nonfinite_windows"] == 2
    from sklearn.metrics import f1_score
    pred = p.argmax(1); pred[bad] = -1
    assert abs(nd["macro_f1_nd"] - 100 * f1_score(y, pred, average="macro", labels=[0, 1, 2], zero_division=0)) < 1e-9


def test_fast_macro_f1_matches_sklearn():
    from sklearn.metrics import f1_score
    la = _script("lod_analysis")
    rng = np.random.default_rng(0)
    for _ in range(50):
        k = int(rng.integers(2, 11))
        y = rng.integers(0, k, 40)
        pred = rng.integers(-1, k, 40)
        ref = 100 * f1_score(y, pred, average="macro", labels=list(range(k)), zero_division=0)
        assert abs(la.macro_f1(y, pred, k) - ref) < 1e-9


def _fake_run(root, unit, tag, f1_shift, nonfinite=0, k=4, n=40, seed=0):
    ds, var, s = unit
    d = root / ds / var / tag / f"seed{s}"
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(k), n // k)
    test = {"clean": None, "noise": {}, "nonfinite_output": {"clean": {"count": 0, "denominator": n}}}
    arrays = {"y": y}
    agg = 0
    la = _script("lod_analysis")
    for fam, mode, snr in [("clean", None, None)] + [(f, m, s_) for f in la.FAMILIES for m in la.MODES for s_ in la.SNRS]:
        correct = rng.random(n) < min(0.95, 0.5 + f1_shift)
        pred = np.where(correct, y, (y + 1) % k)
        probs = np.eye(k)[pred]
        bad = np.zeros(n, bool)
        if fam != "clean" and nonfinite:
            bad[:nonfinite] = True
            agg += nonfinite
        p2 = pred.copy(); p2[bad] = -1
        m = {"macro_f1": la.macro_f1(y, pred, k), "macro_f1_nd": la.macro_f1(y, p2, k),
             "acc_nd": float((p2 == y).mean() * 100), "acc": float((pred == y).mean() * 100)}
        key = la.npz_key(fam, mode, snr)
        arrays[key] = probs
        arrays["nf__" + key] = bad
        if fam == "clean":
            test["clean"] = m
        else:
            test["noise"].setdefault(fam, {}).setdefault(mode, {})[snr] = m
    test["nonfinite_output"]["noise_aggregate"] = {"count": agg, "denominator": n * 60}
    (d / "metrics.json").write_text(json.dumps({"test": test}))
    np.savez(d / "test_probs.npz", **arrays)
    return d


def test_lod_analysis_end_to_end_on_a_fake_results_tree(tmp_path):
    la = _script("lod_analysis")
    units = [("cwru", f"within_{i}HP", s) for i in range(4) for s in range(3)]
    for j, u in enumerate(units):
        _fake_run(tmp_path, u, "phyq_nomed", 0.0, nonfinite=10, seed=j)
        _fake_run(tmp_path, u, "phyq_lsl_front", 0.3, seed=100 + j)
        _fake_run(tmp_path, u, "phyq_linear", 0.1, seed=200 + j)
        _fake_run(tmp_path, u, "noquad_lsl", 0.1, seed=200 + j)       # identical to its partner
        _fake_run(tmp_path, u, "phyq_lsl_all", 0.2, seed=300 + j)
    rep = la.run(tmp_path, b_boot=50, units=units)
    assert rep["H3_primary"]["supported"] is True
    assert rep["H3_primary"]["conditions"]["clean"]["n_pairs"] == 12
    primary = [v for k, v in rep["holm_family"].items() if k.startswith("phyq_lsl_front vs phyq_nomed")]
    assert all(v["reject"] for v in primary)
    secondary = [v for k, v in rep["holm_family"].items() if k.startswith("noquad_lsl")]
    assert all(v["p"] == 1.0 and not v["reject"] for v in secondary)
    assert rep["H4_tierA"]["supported"] is True and rep["H4_tierA"]["total_nonfinite"] == 0
    assert rep["H5"]["sas1.0"]["status"] == "no data"
    assert "| clean |" in la.markdown(rep)


def test_holm_step_down():
    la = _script("lod_analysis")
    r = la.holm({"a": 0.001, "b": 0.03, "c": 0.04})
    assert r["a"]["reject"] and not r["b"]["reject"] and not r["c"]["reject"]   # 0.03 > 0.05/2, then stop
    assert abs(r["b"]["p_holm"] - 0.06) < 1e-12 and abs(r["c"]["p_holm"] - 0.06) < 1e-12
    assert all(la.holm({"a": 0.001, "b": 0.02, "c": 0.04})[k]["reject"] for k in "abc")
