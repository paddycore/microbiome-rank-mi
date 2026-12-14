"""Shared plumbing for the gate checks G0-G3 (prereg/gates_v1.md): cohorts, labels, patient IDs, cached features.

Models
  pre120   "Pretrained": 5head5layer_epoch120_disc, the checkpoint Pope's ensemble was fine-tuned from
  ens1..10 "IBD-adapted": the bodies of Pope's 10 fine-tuned IBD classifiers (ensemble.zip)
  pre0     NOT used by any gate: its file is byte-identical to epoch105 (G0 item 1); G1 builds true random encoders

Evaluation sets
  agp_holdout   AGP-IBD rows in fold `agp_holdout_fold` of a StratifiedGroupKFold over inferred AGP subjects
  hmp2, hv      Pope's cross-study cohorts
  risk_ileum, risk_rectum   RISK (Qiita 1939, E11): one sample per subject in each set; secondary cohorts
Cached features: data/processed/features/e5_<model>_<cohort>.npz (cls, mean: n x 6 x 200 float16), from e5_states.py
(agp_ibd, hmp2, hv) and E11 (risk, no y: labels come from results/e11_meta.csv).
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
G = CFG["gates"]
OUT = ROOT / G["out_dir"]
HEAVY = ROOT / G["heavy_dir"]
FEATURES = ROOT / CFG["paths"]["features_dir"]
PROCESSED = ROOT / "data" / "processed"

PRETRAINED = "pre120"
ADAPTED = [f"ens{i}" for i in range(1, 11)]
COHORTS = ["agp_ibd", "hmp2", "hv", "risk"]
EVAL_SETS = ["agp_holdout", "hmp2", "hv"] + [f"risk_{s.removeprefix('set_')}" for s in G["risk_sets"]]
SET_NAMES = {"agp_holdout": "AGP-IBD hold-out", "hmp2": "HMP2", "hv": "Halfvarson",
             "risk_ileum": "RISK ileum", "risk_rectum": "RISK rectum", "risk_stool": "RISK stool"}


def out_path(name):
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT / name


def heavy_path(name):
    HEAVY.mkdir(parents=True, exist_ok=True)
    return HEAVY / name


@lru_cache(maxsize=None)
def risk_meta():
    m = pd.read_csv(ROOT / G["risk_meta"])
    assert (m.index == np.arange(len(m))).all()
    return m


@lru_cache(maxsize=None)
def labels(cohort):
    """Labels (1 = IBD) in the row order of the cohort's arrays and caches."""
    if cohort == "risk":
        return risk_meta()["y"].to_numpy().astype(int)
    return np.load(PROCESSED / f"{cohort}_y.npy").ravel().astype(int)


@lru_cache(maxsize=None)
def subjects(cohort):
    """Subject ID (str) per row, from the table in config gates.subjects. Checks row order and the labels."""
    t = pd.read_csv(ROOT / G["subjects"][cohort])
    assert (t["row"].to_numpy() == np.arange(len(t))).all(), f"{cohort}: subject table must list every row in order"
    assert t["subject_id"].notna().all(), f"{cohort}: rows without a subject"
    y = labels(cohort)
    assert len(t) == len(y), f"{cohort}: {len(t)} subject rows vs {len(y)} labels"
    if "label" in t:
        assert (t["label"].to_numpy().astype(int) == y).all(), f"{cohort}: subject table labels differ"
    return t["subject_id"].astype(str).to_numpy()


@lru_cache(maxsize=None)
def agp_split():
    """(train rows, hold-out rows) of AGP-IBD, grouped by inferred subject and stratified by label."""
    from sklearn.model_selection import StratifiedGroupKFold
    y, g = labels("agp_ibd"), subjects("agp_ibd")
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0).split(np.zeros(len(y)), y, g))
    return folds[G["agp_holdout_fold"]]


def set_rows(name):
    """(cohort, row indices) behind an evaluation set."""
    if name == "agp_holdout":
        return "agp_ibd", agp_split()[1]
    if name.startswith("risk_"):
        flag = "set_" + name.removeprefix("risk_")
        return "risk", np.flatnonzero(risk_meta()[flag].astype(bool).to_numpy())
    return name, np.arange(len(labels(name)))


def set_labels_groups(name):
    cohort, rows = set_rows(name)
    return labels(cohort)[rows], subjects(cohort)[rows]


@lru_cache(maxsize=None)
def cached_states(model, cohort):
    """(cls, mean) float32 (n, 6, 200) from the E5/E11 cache."""
    z = np.load(FEATURES / f"e5_{model}_{cohort}.npz")
    if "y" in z.files:
        assert (z["y"].astype(int) == labels(cohort)).all(), f"{model}/{cohort}: cached labels differ"
    return z["cls"].astype(np.float32), z["mean"].astype(np.float32)


def last_cls(model, cohort, layer=None):
    layer = G["g2"]["layer"] if layer is None else layer
    return cached_states(model, cohort)[0][:, layer]


def set_features(model, name, layer=None):
    cohort, rows = set_rows(name)
    return last_cls(model, cohort, layer)[rows]


def adapted_body(seed, design="primary"):
    """IBD-adapted body for a head seed. primary: seed s -> ens{s+1} (the 10 shipped fine-tuned models);
    fixed: ens1 for every seed (sensitivity)."""
    return ADAPTED[seed % 10] if design == "primary" else ADAPTED[0]
