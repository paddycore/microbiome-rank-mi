"""Gate 0: infrastructure checks before any idea is tested (prereg/gates_v1.md, G0 items 1-5).

  1 hash     SHA-256 of every checkpoint's state_dict (and of its parts); every state_dict hash must be unique
  2 diff     parameter-by-parameter diff, Pretrained (pre120) vs each IBD-adapted body (ens1..ens10); the premise of
             GPT's Idea A is that the 5 transformer blocks are identical and only the input side differs
  3 subjects every cohort gets a subject_id column (real or inferred, labelled as such); no subject on both sides of
             the AGP train / hold-out split; no sample shared between cohorts
  4 cache    20 random samples per (model, cohort) forwarded again and compared with the cached hidden states
  5 eval     gate_eval.evaluate passes its unit tests, and noise scores give AUROC 0.5 on every evaluation set

Writes results/gates/g0_*.csv, g0_summary.json and g0_summary.md, and (item 3) the subject tables for AGP-IBD
(inferred, same method as src/infer_clusters.py) and RISK (real, from E11's table).

    python src/g0_infra.py                 # all items, in order (about 10 min on a laptop CPU)
    python src/g0_infra.py --items 1 2     # a subset
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import csr_matrix

import gates_common as gc
import pope_model as pm
from gate_eval import evaluate, permutation_check
from tokens import N_VOCAB

N_LAYERS = 5
F16_REL = 2.0 ** -10          # one float16 ULP relative to |x| (float16 keeps 10 explicit mantissa bits)


# --- item 1: hashes -------------------------------------------------------------------------------------------

def epoch_of(name):
    m = re.search(r"epoch(\d+)", name)
    return int(m.group(1)) if m else -1


def checkpoint_dirs():
    """[(name, source, dir)] for every checkpoint shipped with the data."""
    pre = sorted(pm.path("pretrained_dir").glob("*_disc"), key=lambda d: epoch_of(d.name))
    return ([(d.name, "Dryad pretrainedmodels.zip", d) for d in pre]
            + [(d.name, "Dryad ensemble.zip", d) for d in pm.ensemble_dirs()])


def load_sd(d):
    return torch.load(d / "pytorch_model.bin", map_location="cpu", weights_only=True)


def sd_hash(sd, keep=lambda k: True):
    """SHA-256 over sorted keys: name, dtype, shape and raw bytes of each tensor that `keep` accepts."""
    h = hashlib.sha256()
    for k in sorted(sd):
        if not keep(k):
            continue
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def file_hash(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_block(k):
    return ".encoder.layer." in k


def is_input_side(k):
    return ".embeddings" in k     # embeddings.* and embeddings_project.*


def item1():
    rows = []
    for name, source, d in checkpoint_dirs():
        sd = load_sd(d)
        rows.append({"checkpoint": name, "source": source, "path": str(d.relative_to(gc.ROOT)),
                     "file_sha256": file_hash(d / "pytorch_model.bin"), "state_dict_sha256": sd_hash(sd),
                     "blocks_sha256": sd_hash(sd, is_block), "input_side_sha256": sd_hash(sd, is_input_side),
                     "n_tensors": len(sd), "n_params": int(sum(t.numel() for t in sd.values()))})
    t = pd.DataFrame(rows)
    dup = t[t.duplicated("state_dict_sha256", keep=False)]
    groups = [sorted(g.checkpoint) for _, g in dup.groupby("state_dict_sha256")]
    t["duplicate_of"] = t.state_dict_sha256.map(
        {h: ",".join(sorted(g.checkpoint)) for h, g in dup.groupby("state_dict_sha256")}).fillna("")
    t.to_csv(gc.out_path("g0_hashes.csv"), index=False)
    cache_map = {"pre0": pm.CFG["e5"]["untrained_checkpoint"], "pre120": pm.CFG["e4"]["encoder_checkpoint"],
                 **{f"ens{i}": d.name for i, d in enumerate(pm.ensemble_dirs(), start=1)}}
    return {"pass": not groups, "n_checkpoints": len(t), "duplicate_groups": groups,
            "cache_name_to_checkpoint": cache_map,
            "note": "pre0 is excluded from every gate when its checkpoint is a duplicate" if groups else ""}


# --- item 2: Pretrained vs IBD-adapted -----------------------------------------------------------------------

def param_group(k):
    k = k.removeprefix("electra.")
    m = re.match(r"encoder\.layer\.(\d+)\.", k)
    if m:
        return f"block{m.group(1)}"
    return k.rsplit(".", 1)[0]


def diff_rows(a, b, name_a, name_b):
    rows = []
    for k in sorted(set(a) | set(b)):
        if not k.startswith("electra."):
            continue
        if k not in a or k not in b:
            rows.append({"a": name_a, "b": name_b, "param": k, "group": param_group(k), "status": "missing in " +
                         (name_a if k not in a else name_b)})
            continue
        x, y = a[k].float(), b[k].float()
        if x.shape != y.shape:
            rows.append({"a": name_a, "b": name_b, "param": k, "group": param_group(k), "status": "shape differs"})
            continue
        d = (x - y).abs()
        rows.append({"a": name_a, "b": name_b, "param": k, "group": param_group(k),
                     "status": "identical" if torch.equal(a[k], b[k]) else "differs",
                     "max_abs_diff": float(d.max()), "n_diff": int((d > 0).sum()), "numel": x.numel(),
                     "rel_l2": float(torch.linalg.norm(x - y) / (torch.linalg.norm(x) + 1e-12))})
    return rows


def item2():
    dirs = {name: d for name, _, d in checkpoint_dirs()}
    pre_name = pm.CFG["e4"]["encoder_checkpoint"]
    pre = load_sd(dirs[pre_name])
    rows, closest = [], []
    ens = [load_sd(d) for d in pm.ensemble_dirs()]
    for i, sd in enumerate(ens, start=1):
        rows += diff_rows(pre, sd, "pre120", f"ens{i}")
        if i > 1:
            rows += diff_rows(ens[0], sd, "ens1", f"ens{i}")
    t = pd.DataFrame(rows)
    t.to_csv(gc.out_path("g0_param_diff.csv"), index=False)
    vs_pre = t[t.a == "pre120"]
    blocks = vs_pre[vs_pre.group.str.startswith("block")]
    blocks_identical = bool((blocks.status == "identical").all()) and blocks.group.nunique() == N_LAYERS
    differing = sorted(vs_pre[vs_pre.status != "identical"].param.str.removeprefix("electra.").unique())
    if not blocks_identical:   # which pretrained epoch are the blocks closest to?
        for name, d in dirs.items():
            if "epoch" not in name:
                continue
            sd = load_sd(d)
            dist = np.mean([float(torch.linalg.norm(sd[k].float() - e[k].float())) for e in ens for k in sd
                            if is_block(k) and k in e])
            closest.append({"checkpoint": name, "mean_block_l2_to_ens": dist})
    per_ens = vs_pre[vs_pre.status != "identical"].groupby("b").group.apply(lambda g: sorted(set(g))).to_dict()
    ens_vs_ens = t[(t.a == "ens1") & (t.status != "identical")].group.unique().tolist()
    return {"pass": blocks_identical, "blocks_identical_all_10": blocks_identical,
            "params_differing_pre120_vs_ens": differing, "groups_differing_per_ens": per_ens,
            "groups_differing_ens1_vs_others": sorted(ens_vs_ens), "closest_pretrained_by_blocks": closest}


# --- item 3: subjects -----------------------------------------------------------------------------------------

def taxa_matrix(arr):
    """Binary CSR (n, vocab): which taxa each sample shows the model (count > 0)."""
    rows, cols = np.nonzero(arr[:, :, 1] > 0)
    ids = arr[rows, cols, 0].astype(np.int64)
    X = csr_matrix((np.ones(len(ids), dtype=np.float32), (rows, ids)), shape=(len(arr), N_VOCAB))
    X.sum_duplicates()
    X.data[:] = 1.0
    return X


def jaccard_condensed(X, block=1000):
    """Condensed 1 - Jaccard distance between the rows of binary CSR X, built block by block."""
    n = X.shape[0]
    size = np.asarray(X.sum(1)).ravel()
    out = np.empty(n * (n - 1) // 2)
    pos = 0
    XT = X.T.tocsc()
    for s in range(0, n, block):
        e = min(n, s + block)
        inter = (X[s:e] @ XT).toarray()
        for r in range(s, e):
            j = np.arange(r + 1, n)
            ij = inter[r - s, r + 1:]
            out[pos:pos + len(j)] = 1 - ij / (size[r] + size[j] - ij)
            pos += len(j)
    return out


def infer_groups(arr, y, t):
    """Average-linkage clusters on 1 - Jaccard of taxa sets, cut at distance t, within each label
    (src/infer_clusters.py's method). Returns 'label:k' strings."""
    lab = np.empty(len(y), dtype=object)
    X = taxa_matrix(arr)
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        if len(idx) == 1:
            lab[idx] = f"{c}:1"
            continue
        f = fcluster(linkage(jaccard_condensed(X[idx]), "average"), t, "distance")
        lab[idx] = [f"{c}:{k}" for k in f]
    return lab


def calibrated_t():
    lv = pd.read_csv(gc.ROOT / "data" / "subjects" / "inferred" / "levels.csv")
    return float(lv[(lv.cohort == "hv") & (lv.level == "calibrated")].t.iloc[0])


def write_subject_tables():
    """AGP-IBD (inferred) and RISK (real) subject tables, if missing."""
    made = {}
    agp_path = gc.ROOT / gc.G["subjects"]["agp_ibd"]
    if not agp_path.exists():
        arr, y = pm.load_cohort("agp_ibd")
        t = calibrated_t()
        g = infer_groups(arr, y, t)
        agp_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"row": np.arange(len(y)), "sample_id": np.arange(len(y)), "subject_id": g, "label": y}) \
            .to_csv(agp_path, index=False)
        made["agp_ibd"] = f"inferred at t={t:.4f} (Halfvarson-calibrated level of infer_clusters.py)"
    risk_path = gc.ROOT / gc.G["subjects"]["risk"]
    if not risk_path.exists():
        m = gc.risk_meta()
        sets = [c for c in m.columns if c.startswith("set_")]
        out = pd.DataFrame({"row": np.arange(len(m)), "sample_id": m["sample_name"], "subject_id": m["subject"],
                            "label": m["y"].astype(int), **{c: m[c].astype(int) for c in sets}})
        risk_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(risk_path, index=False)
        made["risk"] = "real: host_subject_id from Qiita 1939 via results/e11_meta.csv"
    return made


def sample_keys(arr):
    """One hashable key per sample: its sorted (taxon, count) pairs."""
    keys = []
    for s in arr:
        s = s[s[:, 1] > 0]
        s = s[np.lexsort((s[:, 1], s[:, 0]))]
        keys.append(hashlib.sha1(np.ascontiguousarray(s.astype(np.float64)).tobytes()).hexdigest())
    return keys


def cohort_array(cohort):
    if cohort == "risk":
        return np.load(gc.PROCESSED / gc.G["risk_samples"])
    return pm.load_cohort(cohort)[0]


def item3():
    made = write_subject_tables()
    rows, ok = [], True
    for c in gc.COHORTS:
        g = gc.subjects(c)
        y = gc.labels(c)
        s = pd.Series(g).value_counts()
        mixed = pd.DataFrame({"g": g, "y": y}).groupby("g").y.nunique().gt(1).sum()
        ok &= mixed == 0
        rows.append({"cohort": c, "id_type": gc.G["id_type"][c], "n_samples": len(g), "n_subjects": len(s),
                     "max_samples_per_subject": int(s.max()), "mixed_label_subjects": int(mixed),
                     "table": gc.G["subjects"][c]})
    tr, ho = gc.agp_split()
    g = gc.subjects("agp_ibd")
    leak_agp = len(set(g[tr]) & set(g[ho]))
    ok &= leak_agp == 0
    for name in gc.EVAL_SETS:
        if name.startswith("risk_"):
            _, grp = gc.set_labels_groups(name)
            ok &= len(set(grp)) == len(grp)          # one sample per subject in each RISK set
    keys = {c: sample_keys(cohort_array(c)) for c in gc.COHORTS}
    shared = {f"{a}~{b}": len(set(keys[a]) & set(keys[b])) for i, a in enumerate(gc.COHORTS) for b in gc.COHORTS[i + 1:]}
    ok &= sum(shared.values()) == 0
    pd.DataFrame(rows).to_csv(gc.out_path("g0_subjects.csv"), index=False)
    return {"pass": bool(ok), "tables_written": made, "cohorts": rows, "agp_holdout_rows": len(ho),
            "agp_subjects_in_both_train_and_holdout": leak_agp, "identical_samples_across_cohorts": shared}


# --- item 4: cache --------------------------------------------------------------------------------------------

def cache_models():
    """{cache name: loader of an ElectraModel body}."""
    pre = pm.path("pretrained_dir")
    out = {"pre120": lambda: pm.load_encoder(),
           "pre0": lambda: pm.load_encoder(pre / pm.CFG["e5"]["untrained_checkpoint"])}
    for i, d in enumerate(pm.ensemble_dirs(), start=1):
        out[f"ens{i}"] = lambda d=d: pm.load_classifier(d).electra
    return out


def cache_check(fresh, cached, atol):
    """(max |fresh - cached|, worst ratio |Δ| / (atol + F16_REL |cached|)). ratio <= 1 passes: the cache is float16,
    so the 1e-4 rule is applied on top of float16 rounding."""
    d = np.abs(fresh - cached)
    return float(d.max()), float((d / (atol + F16_REL * np.abs(cached))).max())


def item4():
    g0 = gc.G["g0"]
    rng = np.random.default_rng(0)
    table = pm.input_table()
    ids = {c: pm.pope_order(cohort_array(c))[0] for c in gc.COHORTS}
    pick = {c: np.sort(rng.choice(len(v), size=min(g0["cache_samples"], len(v)), replace=False)) for c, v in ids.items()}
    rows = []
    for name, load in cache_models().items():
        body = load().eval()
        for c in gc.COHORTS:
            path = gc.FEATURES / f"e5_{name}_{c}.npz"
            if not path.exists():
                rows.append({"model": name, "cohort": c, "status": "no cache"})
                continue
            z = np.load(path)
            cls, mean = pm.all_layer_features(body, ids[c][pick[c]], table)
            r = pick[c]
            mc, rc = cache_check(cls, z["cls"][r].astype(np.float32), g0["cache_atol"])
            mm, rm = cache_check(mean, z["mean"][r].astype(np.float32), g0["cache_atol"])
            rows.append({"model": name, "cohort": c, "status": "checked", "n": len(r), "max_abs_diff_cls": mc,
                         "max_abs_diff_mean": mm, "worst_ratio": max(rc, rm), "pass": max(rc, rm) <= 1.0})
    t = pd.DataFrame(rows)
    t.to_csv(gc.out_path("g0_cache.csv"), index=False)
    used = t[t.model != "pre0"]
    return {"pass": bool((used.status == "checked").all() and used["pass"].all()),
            "max_abs_diff": float(used[["max_abs_diff_cls", "max_abs_diff_mean"]].max().max()),
            "worst_ratio": float(used.worst_ratio.max()),
            "missing": t[t.status != "checked"][["model", "cohort"]].values.tolist(),
            "pre0_note": "pre0 checked for the record only; no gate uses it"}


# --- item 5: evaluate() ---------------------------------------------------------------------------------------

def item5():
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", str(gc.ROOT / "src" / "test_gate_eval.py")],
                       capture_output=True, text=True, cwd=gc.ROOT / "src")
    tests_ok = r.returncode == 0
    rows = []
    rng = np.random.default_rng(1)
    for name in gc.EVAL_SETS:
        y, grp = gc.set_labels_groups(name)
        perm = permutation_check(y, grp, n_perm=1000, seed=0)
        ev = evaluate(rng.normal(size=len(y)), y, grp, n_boot=gc.G["n_boot"], seed=0)
        rows.append({"set": name, **{f"perm_{k}": v for k, v in perm.items()}, "noise_patient_auroc": ev["patient_auroc"],
                     "noise_ci_lo": ev["patient_ci_lo"], "noise_ci_hi": ev["patient_ci_hi"],
                     "n_patients": ev["n_patients"], "n_pos_patients": ev["n_pos_patients"],
                     "n_neg_patients": ev["n_neg_patients"]})
    t = pd.DataFrame(rows)
    t.to_csv(gc.out_path("g0_eval_check.csv"), index=False)
    centred = bool((t.perm_mean - 0.5).abs().max() <= 0.02)
    return {"pass": tests_ok and centred, "unit_tests": r.stdout.strip().splitlines()[-1] if r.stdout else r.stderr[-300:],
            "permutation_mean_max_dev_from_half": float((t.perm_mean - 0.5).abs().max())}


ITEMS = {1: ("hash", item1), 2: ("diff", item2), 3: ("subjects", item3), 4: ("cache", item4), 5: ("evaluate", item5)}


def write_summary(res):
    path = gc.out_path("g0_summary.json")
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(res)
    old["timestamp"] = datetime.now().isoformat(timespec="seconds")
    path.write_text(json.dumps(old, indent=2, default=str))
    return old


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", nargs="+", type=int, default=list(ITEMS))
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    res = {}
    for i in args.items:
        name, f = ITEMS[i]
        print(f"G0 item {i} ({name}) ...", flush=True)
        res[f"item{i}_{name}"] = f()
        print(json.dumps(res[f"item{i}_{name}"], indent=1, default=str)[:1500], flush=True)
    s = write_summary(res)
    items = [k for k in s if k.startswith("item")]
    print("G0:", {k: s[k]["pass"] for k in sorted(items)})


if __name__ == "__main__":
    main()
