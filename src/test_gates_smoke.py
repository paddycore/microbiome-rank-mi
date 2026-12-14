"""End-to-end smoke test of the gate scripts (G0-G3) on a tiny synthetic copy of the data layout.

It checks that every script runs and writes its summary, not what the numbers are. The fixture mirrors the real
layout: 9 pretrained checkpoints' worth of names (epoch0 a byte copy of epoch105, as found on disk), 10 fine-tuned
classifiers whose transformer blocks equal epoch120's, four cohorts with repeated samples per patient, and E5-style
caches. Takes about a minute on a laptop CPU.

    python -m pytest -q src/test_gates_smoke.py
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

SRC = Path(__file__).resolve().parent
N_VOCAB = 26726


def _samples(rng, n_patients, per, pos_frac, n_taxa=(15, 120), shift=0):
    """(arr (n,512,2), y, patient) with samples of one patient sharing most taxa; IBD samples are less rich."""
    arr, y, pid = [], [], []
    for p in range(n_patients):
        lab = int(rng.random() < pos_frac) if p > 1 else p
        base = rng.choice(np.arange(shift, shift + 3000), size=n_taxa[1], replace=False)
        for _ in range(rng.integers(per[0], per[1] + 1)):
            k = int(rng.integers(*n_taxa)) // (2 if lab else 1) + 5
            taxa = np.unique(np.r_[base[:k], rng.integers(0, N_VOCAB, 3)])[:512]
            counts = np.sort(rng.integers(1, 500, len(taxa)))[::-1].astype(float)
            s = np.zeros((512, 2))
            s[:len(taxa), 0], s[:len(taxa), 1] = taxa, counts
            arr.append(s)
            y.append(lab)
            pid.append(p)
    return np.array(arr), np.array(y), np.array(pid)


def _save(model, d):
    """save_pretrained, then store the weights as pytorch_model.bin like the Dryad checkpoints."""
    model.save_pretrained(d)
    (d / "model.safetensors").unlink(missing_ok=True)
    torch.save(model.state_dict(), d / "pytorch_model.bin")


def build(root):
    from transformers import ElectraConfig, ElectraForPreTraining, ElectraForSequenceClassification

    shutil.copytree(SRC, root / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(SRC.parent / "config.yaml", root / "config.yaml")
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    raw, proc, res = root / "data/raw", root / "data/processed", root / "results"
    for d in (raw / "microbiomedata/microbiomedata", proc / "features", res, root / "data/subjects/inferred"):
        d.mkdir(parents=True, exist_ok=True)
    np.save(raw / "vocab_embeddings.npy", rng.normal(0, 0.3, (N_VOCAB, 8)).astype(np.float32))
    cfg = ElectraConfig(vocab_size=10, embedding_size=8, hidden_size=16, num_hidden_layers=5, num_attention_heads=4,
                        intermediate_size=32, max_position_embeddings=520, hidden_dropout_prob=0.1)
    pre_dir = raw / "pretrainedmodels/pretrainedmodels"
    for e in (15, 105, 120):
        _save(ElectraForPreTraining(cfg), pre_dir / f"5head5layer_epoch{e}_disc")
    shutil.copytree(pre_dir / "5head5layer_epoch105_disc", pre_dir / "5head5layer_epoch0_disc")
    base = ElectraForPreTraining.from_pretrained(pre_dir / "5head5layer_epoch120_disc").electra.state_dict()
    for i in range(1, 11):
        m = ElectraForSequenceClassification(ElectraConfig(**{**cfg.to_dict(), "num_labels": 2}))
        sd = {k: v.clone() for k, v in base.items()}
        for k in sd:
            if "embeddings_project" in k or "embeddings.LayerNorm" in k:
                sd[k] += 0.05 * torch.randn_like(sd[k])
        m.electra.load_state_dict(sd)
        _save(m, raw / f"ensemble/ensemble/run{i}_epoch0_disc")

    cohorts = {"agp_ibd": _samples(rng, 200, (1, 2), 0.2), "hmp2": _samples(rng, 25, (1, 4), 0.7, shift=500),
               "hv": _samples(rng, 25, (1, 4), 0.7, shift=900), "risk": _samples(rng, 70, (1, 1), 0.6, shift=1300)}
    files = {"agp_ibd": ("total_IBD_512.npy", "total_IBD_label.npy"), "hmp2": ("schirmer_IBD_512_otu.npy",
             "schirmer_IBD_labels.npy"), "hv": ("halfvarson_512_otu.npy", "halfvarson_IBD_labels.npy")}
    meta = []
    for c, (arr, y, pid) in cohorts.items():
        if c == "risk":
            np.save(proc / "risk_512.npy", arr)
            n = len(y)
            sets = np.array(["ileum", "rectum"] * n)[:n]
            pd.DataFrame({"sample_name": [f"r{i}" for i in range(n)], "subject": pid, "y": y,
                          "set_ileum": (sets == "ileum").astype(int), "set_rectum": (sets == "rectum").astype(int),
                          "set_stool": 0, "depth": arr[:, :, 1].sum(1)}).to_csv(res / "e11_meta.csv", index=False)
            continue
        np.save(raw / "microbiomedata/microbiomedata" / files[c][0], arr)
        np.save(raw / "microbiomedata/microbiomedata" / files[c][1], y)
        np.save(proc / f"{c}_y.npy", y)
        depth = arr[:, :, 1].sum(1) + rng.integers(0, 1000, len(y))
        n_taxa = (arr[:, :, 1] > 0).sum(1)
        meta += [{"cohort": c, "index": i, "y": int(y[i]), "depth": int(depth[i]),
                  "log10_depth": float(np.log10(depth[i])), "n_taxa": int(n_taxa[i])} for i in range(len(y))]
        if c in ("hmp2", "hv"):
            out = root / ("data/subjects/hv_subjects.csv" if c == "hv" else "data/subjects/inferred/hmp2_subjects_calibrated.csv")
            pd.DataFrame({"row": np.arange(len(y)), "sample_id": np.arange(len(y)),
                          "subject_id": [f"{y[i]}:{pid[i]}" for i in range(len(y))], "label": y}).to_csv(out, index=False)
    pd.DataFrame(meta).to_csv(res / "e5_meta.csv", index=False)
    pd.DataFrame([{"cohort": "hv", "level": "calibrated", "t": 0.687, "clusters": 25, "control_clusters": 5,
                   "max_size": 4}]).to_csv(root / "data/subjects/inferred/levels.csv", index=False)

    sys.path.insert(0, str(root / "src"))
    try:
        import importlib
        import pope_model as pm
        importlib.reload(pm)
        assert pm.ROOT == root
        table = pm.input_table()
        bodies = {"pre0": pm.load_encoder(pre_dir / "5head5layer_epoch0_disc"), "pre120": pm.load_encoder()}
        for i, d in enumerate(pm.ensemble_dirs(), start=1):
            bodies[f"ens{i}"] = pm.load_classifier(d).electra
        for name, body in bodies.items():
            for c, (arr, y, _) in cohorts.items():
                cls, mean = pm.all_layer_features(body.eval(), pm.pope_order(arr)[0], table)
                extra = {} if c == "risk" else {"y": y}
                np.savez_compressed(proc / f"features/e5_{name}_{c}.npz", cls=cls.astype(np.float16),
                                    mean=mean.astype(np.float16), **extra)
    finally:
        sys.path.remove(str(root / "src"))
        for mod in ("pope_model", "tokens"):
            sys.modules.pop(mod, None)


def _run(root, *args):
    r = subprocess.run([sys.executable, *args], cwd=root, capture_output=True, text=True)
    assert r.returncode == 0, f"{args}\nSTDOUT\n{r.stdout[-3000:]}\nSTDERR\n{r.stderr[-3000:]}"
    return r.stdout


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    """The synthetic layout, with G0 already run (it writes the AGP and RISK subject tables the others need)."""
    r = tmp_path_factory.mktemp("gates")
    build(r)
    _run(r, "src/g0_infra.py")
    return r


def test_gates_end_to_end(root):
    tmp_path = root
    out = tmp_path / "results/gates"
    g0 = json.loads((out / "g0_summary.json").read_text())
    assert g0["item1_hash"]["pass"] is False                       # epoch0 == epoch105 is caught
    assert ["5head5layer_epoch0_disc", "5head5layer_epoch105_disc"] in g0["item1_hash"]["duplicate_groups"]
    assert g0["item2_diff"]["blocks_identical_all_10"] is True
    assert g0["item3_subjects"]["pass"] is True
    assert g0["item4_cache"]["pass"] is True
    assert g0["item5_evaluate"]["pass"] is True
    _run(tmp_path, "src/g1_random_init.py", "--extract", "--probe", "--report", "--jobs", "2")
    g1 = json.loads((out / "g1_summary.json").read_text())
    assert set(g1["per_target"]) == {"log_ntaxa", "log_depth", "log_depth_resid"}
    _run(tmp_path, "src/g2_heads.py", "--train", "--report", "--jobs", "2")
    g2 = json.loads((out / "g2_summary.json").read_text())
    assert "verdict" in g2 and len(g2["primary"]["delta_pre"]) == 10
    _run(tmp_path, "src/g3_whitening.py", "--jobs", "2", "--smoke-test-all-parts")
    g3 = json.loads((out / "g3_summary.json").read_text())
    assert len(g3["part_a"]) == 11
    assert "verdict" in g3 and "part_c" in g3


def test_w1_mechanism(root):
    """Week-1 exploratory script: trains, analyses, and paired/single on T0 reproduces G2's primary Δ exactly."""
    _run(root, "src/w1_mechanism.py", "--train", "--analyze", "--jobs", "2", "--seeds", "2", "--heads", "pope",
         "linear_nodrop", "pope_lr10x", "--transforms", "T0", "T1v", "T2", "RZ", "--n-boot", "50")
    out = root / "results/mech"
    d = pd.read_csv(out / "w1_d.csv")
    assert set(d.estimand) == {"single", "perhead", "ensemble"} and set(d.seeding) == {"paired", "offset"}
    assert (out / "w1_summary.md").exists() and (root / "figures/fig_w1_transforms.png").exists()
    geo = pd.read_csv(out / "w1_geometry.csv")
    rms = geo[geo["transform"].isin(["T1", "T2", "T3", "R", "RZ"])].rms_norm.to_numpy()   # sqrt(hidden size)
    assert np.allclose(rms, rms[0], rtol=1e-4) and abs(rms[0] ** 2 - round(rms[0] ** 2)) < 1e-3
    con = pd.read_csv(out / "w1_contrasts.csv")
    assert {"D(T2) - D(T0)", "D(RZ) - D(T2)", "D(T0, pope_lr10x) - D(T0, pope)"} <= set(con.contrast)
    assert set(d[d["head"] == "pope_lr10x"]["transform"]) == {"T0"}                    # lr heads: raw only
    # the T0 / pope / paired heads are G2's heads (same seed, same data, epochs 1 and 10 unaffected by the length)
    import importlib
    sys.path.insert(0, str(root / "src"))
    try:
        for mod in ("gates_common", "g2_heads", "w1_mechanism", "e5b_head", "pope_model", "tokens"):
            sys.modules.pop(mod, None)
        g2 = importlib.import_module("g2_heads")
        w1 = importlib.import_module("w1_mechanism")
        ref, _, _ = g2.run_head("ens1", 0, keep_weights=False)
        z = np.load(w1.score_file("T0", "pope", "paired"))
        i = [k for k, (b, s) in enumerate(zip(z["bodies"], z["seeds"])) if b == "ens1" and s == 0][0]
        assert np.allclose(z["hmp2"][i], ref["hmp2"][[1, 10]], atol=1e-6)
    finally:
        sys.path.remove(str(root / "src"))
        for mod in ("gates_common", "g2_heads", "w1_mechanism", "e5b_head", "pope_model", "tokens"):
            sys.modules.pop(mod, None)


def test_w1_speed(root):
    """Week-1 close-out: 60-epoch curves and disease-direction geometry; epochs 1 and 10 are w1's T0/pope heads."""
    _run(root, "src/w1_speed.py", "--train", "--analyze", "--jobs", "2", "--seeds", "2", "--epochs", "12")
    out = root / "results/mech"
    for f in ("w1s_summary.md", "w1s_curves.csv", "w1s_direction.csv", "w1s_correlations.csv"):
        assert (out / f).exists(), f
    assert (root / "figures/fig_w1s_curves.png").exists()
    geo = pd.read_csv(out / "w1s_direction.csv")
    assert len(geo) == 11 and (geo.share_pc1.between(0, 1)).all()
    import importlib
    sys.path.insert(0, str(root / "src"))
    mods = ("gates_common", "w1_mechanism", "w1_speed", "e5b_head", "pope_model", "tokens")
    try:
        for mod in mods:
            sys.modules.pop(mod, None)
        w1 = importlib.import_module("w1_mechanism")
        ws = importlib.import_module("w1_speed")
        ref = w1.run_head("ens3", 1, "T0", "pope", "paired")
        z = np.load(ws.score_file())
        i = [k for k, (b, s) in enumerate(zip(z["bodies"], z["seeds"])) if b == "ens3" and s == 1][0]
        assert np.allclose(z["risk_ileum"][i][[1, 10]], ref["risk_ileum"], atol=1e-6)
    finally:
        sys.path.remove(str(root / "src"))
        for mod in mods:
            sys.modules.pop(mod, None)


def test_w2_swap(root):
    """Week-2 component swap: groups cover every differing parameter, all four groups reproduce ens<i>."""
    _run(root, "src/w2_swap.py", "--extract", "--heads", "--analyze", "--ens", "1", "2", "--seeds", "2", "--jobs", "2",
         "--n-boot", "50")
    out = root / "results/mech"
    chk = json.loads((out / "w2_checks.json").read_text())
    assert chk["all_differing_params_in_groups"] is True
    assert all(r["pass"] for r in chk["reproduction"]) and len(chk["reproduction"]) == 2
    geo = pd.read_csv(out / "w2_geometry.csv")
    assert len(geo) == (1 + 2 + 2 * 8) * 6                     # pre120, ens1-2, 16 hybrids; 6 layers each
    d = pd.read_csv(out / "w2_d.csv")
    assert set(d.model) == set(geo.model)
    # hybrids that take only groups the fixture never changed (pos, tt) are pre120 itself
    g5 = geo[geo.layer == 5].set_index("model")
    assert np.isclose(g5.loc["add_pos_ens1", "var_dmu"], g5.loc["pre120", "var_dmu"], rtol=1e-3)
    assert (out / "w2_summary.md").exists() and (root / "figures/fig_w2_swap.png").exists()


def test_w2_micro16s(root):
    """Week-2 Micro16S check on synthetic E9-style features (three bodies, 256-d is not needed: 12-d here)."""
    rng = np.random.default_rng(1)
    feats = root / "data/processed/features"
    for b in ("pre", "rand", "bag"):
        for c in ("agp_ibd", "hmp2", "hv"):
            y = np.load(root / f"data/processed/{c}_y.npy").ravel().astype(int)
            X = rng.normal(0, 1, (len(y), 12)) + 0.5 * y[:, None] * rng.normal(0, 1, 12)
            np.savez_compressed(feats / f"e9_{b}_{c}.npz", X=X.astype(np.float32), y=y)
    _run(root, "src/w2_micro16s.py", "--train", "--analyze", "--jobs", "2", "--seeds", "2", "--epochs", "12",
         "--n-boot", "50")
    out = root / "results/mech"
    d = pd.read_csv(out / "w2m_d.csv")
    assert set(d.mult) == {1, 3, 10} and set(d.body) == {"pre", "rand", "bag"}
    assert d[d.mult == 1].valid.all()                                  # lr x1 is its own reference
    assert len(pd.read_csv(out / "w2m_geometry.csv")) == 6
    assert (out / "w2m_summary.md").exists() and (root / "figures/fig_w2m_lr.png").exists()


def test_w3_direction(root):
    """Week-3 direction interventions: the maps hit their target variance, raw heads are w1's T0/pope/paired heads."""
    _run(root, "src/w3_direction.py", "--train", "--analyze", "--jobs", "2", "--seeds", "2", "--n-boot", "50")
    out = root / "results/mech"
    maps = pd.read_csv(out / "w3_maps.csv")
    cfg = json.loads((out / "w3_config.json").read_text())
    up = maps[(maps.cell == "pre_up")].iloc[0]
    assert np.isclose(up.v_dmu_after, cfg["v_ens_geomean"], rtol=1e-6)
    down = maps[maps.cell == "ens_down"]
    assert len(down) == 10 and np.allclose(down.v_dmu_after, cfg["v_pre"], rtol=1e-6)
    ctrl = maps[maps.cell.isin(["pre_rand", "ens_pc"])]
    assert (ctrl.cos_w_u < 1e-8).all() and np.allclose(ctrl.v_dmu_after, ctrl.v_dmu_before, rtol=1e-6)
    m = pd.read_csv(out / "w3_m.csv")
    assert set(m.cell) == set(maps.cell) and m.M.notna().all()
    assert (out / "w3_summary.md").exists() and (root / "figures/fig_w3_direction.png").exists()
    import importlib
    sys.path.insert(0, str(root / "src"))
    mods = ("gates_common", "w1_mechanism", "w3_direction", "e5b_head", "pope_model", "tokens")
    try:
        for mod in mods:
            sys.modules.pop(mod, None)
        w1 = importlib.import_module("w1_mechanism")
        w3 = importlib.import_module("w3_direction")
        a, b = np.load(w3.score_file("raw")), np.load(w1.score_file("T0", "pope", "paired"))
        ia = {(str(x), int(s)): i for i, (x, s) in enumerate(zip(a["bodies"], a["seeds"]))}
        for i, (x, s) in enumerate(zip(b["bodies"], b["seeds"])):
            assert np.allclose(a["hmp2"][ia[(str(x), int(s))]], b["hmp2"][i], atol=1e-6)
        # unchanged bodies keep the raw heads inside a cell
        z = w3.merged("pre_up", {k: a[k] for k in a.files})
        j = [i for i, x in enumerate(a["bodies"]) if x == "ens2"][0]
        assert np.array_equal(z["risk_ileum"][j], a["risk_ileum"][j])
    finally:
        sys.path.remove(str(root / "src"))
        for mod in mods:
            sys.modules.pop(mod, None)


def test_w3_precision(root):
    """Week-3 precision at Zhou's size, on the w1 and w3 heads already trained above."""
    _run(root, "src/w3_precision.py", "--studies", "60", "--nested", "3", "--inner", "40", "--n-boot", "50")
    d = pd.read_csv(root / "results/mech/w3p_precision.csv")
    assert {"D", "lr10x - lr1", "M(cov)", "M(pre_up)", "M(ens_down)"} <= set(d.estimand)
    assert (d.sim_sd > 0).all() and d.power_approx.between(0, 1).all()
    nested = d.estimand.isin(["D", "lr10x - lr1", "M(cov)", "M(pre_up)", "M(ens_down)", "M(swap)"])
    assert (d[nested].n_nested == 3).all() and (d[~nested].n_nested == 0).all()
    assert (root / "results/mech/w3p_summary.md").exists()


def test_w3_zhou_states(root, tmp_path):
    """Zhou hidden states for the 12 bodies from a mapped (n, 512, 2) array, in e5_states' format."""
    rng = np.random.default_rng(3)
    work = tmp_path / "zhou"
    work.mkdir()
    arr, _, _ = _samples(rng, 6, (1, 1), 0.5)
    np.save(work / "zhou2018_512.npy", arr)
    (work / "zhou2018_runs.txt").write_text("".join(f"ERR{i}\n" for i in range(len(arr))))
    (root / "prereg").mkdir(exist_ok=True)
    shutil.copy(SRC.parent / "prereg" / "zhou_run_ids.txt", root / "prereg" / "zhou_run_ids.txt")
    _run(root, "src/w3_zhou.py", "states", "--work", str(work))
    files = sorted((work / "features").glob("e5_*_zhou2018.npz"))
    assert len(files) == 12
    z = np.load(work / "features/e5_ens3_zhou2018.npz")
    assert z["cls"].shape[:2] == (len(arr), 6) and "y" not in z.files
    assert len((root / "results/w3/zhou_digests.txt").read_text().splitlines()) == 3 + 12


def test_w3_shortcut(root):
    """Week-3 richness/depth check on w1's T0/pope/paired heads; residualising removes the covariates exactly."""
    _run(root, "src/w3_shortcut.py", "--n-boot", "50")
    out = root / "results/mech"
    d = pd.read_csv(out / "w3s_d.csv")
    assert set(d.scores) == {"raw", "residualised"} and len(pd.read_csv(out / "w3s_m.csv")) == 4
    assert (out / "w3s_summary.md").exists()
    import importlib
    sys.path.insert(0, str(root / "src"))
    try:
        sys.modules.pop("w3_shortcut", None)
        ws = importlib.import_module("w3_shortcut")
        X = np.random.default_rng(0).normal(size=(30, 2))
        p = 1 / (1 + np.exp(-(0.3 + X @ [1.0, -2.0])))
        assert np.allclose(ws.residualise(p[None, None], X), 0, atol=1e-8)
    finally:
        sys.path.remove(str(root / "src"))
        sys.modules.pop("w3_shortcut", None)


def test_w4_confirm(root, tmp_path):
    """prereg-v2 confirmation on a synthetic cohort: blind scoring reproduces w1's heads, then a one-time join."""
    rng = np.random.default_rng(4)
    work = tmp_path / "zhou"
    work.mkdir()
    arr, y, _ = _samples(rng, 50, (1, 1), 0.5)
    runs = [f"ERR{i}" for i in range(len(arr))]
    np.save(work / "zhou2018_512.npy", arr)
    (work / "zhou2018_runs.txt").write_text("".join(f"{r}\n" for r in runs))
    (root / "prereg").mkdir(exist_ok=True)
    shutil.copy(SRC.parent / "prereg" / "zhou_run_ids.txt", root / "prereg" / "zhou_run_ids.txt")
    _run(root, "src/w3_zhou.py", "states", "--work", str(work))
    (root / "results/w3").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"run": runs, "mapped_pairs": arr[:, :, 1].sum(1)}).to_csv(root / "results/w3/zhou_qc.csv", index=False)
    _run(root, "src/w4_confirm.py", "score", "--work", str(work), "--seeds", "2", "--jobs", "2")
    chk = json.loads((root / "results/w4/score_check.json").read_text())
    assert chk["reproducibility_max_abs_diff"] <= 1e-6 and chk["n_heads"] == 2 * 11 * 2
    key = tmp_path / "key.tsv"
    key.write_text("".join(f"{r}\t{'CD' if v else 'HC'}\n" for r, v in sorted(zip(runs, y))))
    _run(root, "src/w4_confirm.py", "join", "--work", str(work), "--key", str(key), "--no-hash-check", "--n-boot", "50")
    res = json.loads((root / "results/w4/confirm_result.json").read_text())
    p = res["primary"]
    assert set(p["decision"]) == {"H1", "reversal", "H2", "H3"}
    assert res["retention"]["CD"]["after_qc"] == int(y.sum()) and "M_cov" in p and "C_lr" in p
    lo, hi = p["pope"]["D_ci"]
    assert lo <= p["pope"]["D"] <= hi
    deep = arr[:, :, 1].sum(1) >= 5000
    assert res["retention"]["CD"]["at_5000"] == int((y.astype(bool) & deep).sum())
    assert len(pd.read_csv(root / "results/w4/confirm_bodies.csv")) == 2 * 11
