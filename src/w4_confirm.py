"""prereg-v2 confirmation analysis (DRAFT until prereg-v2 is locked): score Zhou blind, then join the key once.

Two steps, run in this order and never the other way round:

  score   Retrain w1's heads (Pope's head at lr 0.01 and lr 0.1, bodies pre120 and ens1..10, paired seeds 0-9, AGP
          training rows of the G2 split) and record P(IBD) at head epochs 1 and 10 on the AGP hold-out and on the
          confirmation cohort's layer-5 [CLS] (from `w3_zhou.py states`). Reproducibility check: every AGP hold-out
          score must equal w1's stored score (T0, same head, paired) within 1e-6, or nothing is written. Writes
          run-keyed predictions to <work>/w4_predictions.npz and their SHA-256 to results/w4/predictions.sha256,
          to be committed before the key is fetched. Reads no label of the cohort.
  join    Reads the scoring key (run_accession<TAB>CD|HC per line, no header), checks its SHA-256 against the
          prereg's, checks the predictions' SHA-256 against the committed one, joins once, and computes:
            per head and epoch: AUROC (one run = one person), CD positive
            D        mean over seeds of Delta(pre120) - mean over seeds and ens1..10 of Delta(ens), Delta = AUROC(e10)
                     - AUROC(e1)  (w1's perhead estimand), for each head
            C_lr     D(lr x10) - D(lr x1)
            M_cov    D(lr x1) - D(lr x1 on residualised scores): each head's logit P(IBD) regressed on [1, log n_taxa,
                     log depth] across the cohort's runs (no labels; n_taxa = tokens in the 512 input, depth = mapped
                     read pairs before the cap, from results/w3/zhou_qc.csv), D recomputed on the residuals
            secondary: Delta and AUROC per body, the ensemble estimand (mean P(IBD) over ens1..10 per seed) and
                     the single estimand (seed s -> ens{s+1})
          5,000 class-stratified bootstrap draws (default_rng(2026); within each class the original count with
          replacement; the same indices for everything), 95% percentile intervals, and the prereg's decision rules:
            H1  D (lr x1) > 0: supported if the CI is wholly above 0, contradicted if wholly below, else unresolved;
                "reversal" only if also mean Delta(pre120) > 0 and mean Delta(ens) < 0
            H2  C_lr < 0, read only if H1 is supported
            H3  M_cov > 0 (richness and depth carry D), read only if H1 is supported
          Feasibility: fewer than MIN_PER_CLASS persons in either class after QC -> report counts only.
          Sensitivity: the same analysis on the runs with >= 5,000 mapped pairs (the codex draft's floor).

    python src/w4_confirm.py score --jobs 6
    python src/w4_confirm.py join --key <key.tsv>
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

import gates_common as gc
import w1_mechanism as w1
from e5b_head import predict_ibd, train_head
from gate_eval import auroc_rows
from w3_shortcut import residualise

COHORT = "zhou2018"
DEFAULT_WORK = Path.home() / "confirm_work" / "zhou2018"
HEADS = ["pope", "pope_lr10x"]
KEY_SHA256 = "1223eaf593209baa5f30089a53b9c26012e0758bb2b6b07d6a1268481a383f36"
N_BOOT, BOOT_SEED = 5000, 2026
MIN_PER_CLASS = 20
SENSITIVITY_FLOOR = 5000           # the codex draft's mapped-pair floor; prereg-v2's primary floor is w3_zhou's 3,000
OUT = gc.ROOT / "results" / "w4"


def out(name):
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT / name


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --- score (label-free) ---------------------------------------------------------------------------------------

def confirm_features(work, body):
    z = np.load(work / "features" / f"e5_{body}_{COHORT}.npz")
    return z["cls"][:, gc.G["g2"]["layer"]].astype(np.float32), z["runs"].astype(str)


def run_head(body, seed, head, work):
    torch.set_num_threads(1)
    Xtr, ytr, sets = w1.body_sets(body)
    Xc, _ = confirm_features(work, body)
    targets = {"agp_holdout": sets["agp_holdout"], "confirm": Xc}
    scores = {k: np.empty((2, len(v)), dtype=np.float32) for k, v in targets.items()}

    def record(epoch, h):
        if epoch in (w1.E1, w1.E10):
            for k, v in targets.items():
                scores[k][int(epoch == w1.E10)] = predict_ibd(h, v)

    train_head(Xtr, ytr, w1.ALL_HEADS[head], seed, on_epoch=record)     # paired seeding
    return scores


def score(work, seeds, jobs):
    runs = None
    for b in w1.BODIES:
        _, r = confirm_features(work, b)
        assert runs is None or (r == runs).all(), f"{b}: run order differs between feature files"
        runs = r
    import w4_confirm as m
    grid = [(h, b, s) for h in HEADS for b in w1.BODIES for s in seeds]
    res = Parallel(n_jobs=jobs)(delayed(m.run_head)(b, s, h, work) for h, b, s in grid)
    worst = 0.0
    for h in HEADS:
        ref = np.load(w1.score_file("T0", h, "paired"))
        idx = {(str(b), int(s)): i for i, (b, s) in enumerate(zip(ref["bodies"], ref["seeds"]))}
        for (hh, b, s), r in zip(grid, res):
            if hh == h:
                worst = max(worst, float(np.abs(r["agp_holdout"] - ref["agp_holdout"][idx[(b, s)]]).max()))
    if worst > 1e-6:
        raise SystemExit(f"reproducibility check failed: AGP hold-out scores differ from w1's by up to {worst:.2e}")
    path = work / "w4_predictions.npz"
    np.savez(path, runs=runs, heads=np.array([g[0] for g in grid]), bodies=np.array([g[1] for g in grid]),
             seeds=np.array([g[2] for g in grid]), scores=np.stack([r["confirm"] for r in res]))
    digest = sha256(path)
    out("predictions.sha256").write_text(f"{digest}  w4_predictions.npz\n")
    out("score_check.json").write_text(json.dumps({"reproducibility_max_abs_diff": worst, "n_runs": len(runs),
                                                   "n_heads": len(grid), "predictions_sha256": digest}, indent=2))
    print(f"{len(grid)} heads, {len(runs)} runs; reproducibility max |diff| {worst:.1e}; SHA-256 {digest}")
    print("Commit results/w4/predictions.sha256 now, before the key is fetched.")


# --- join (the one unblinding step) -----------------------------------------------------------------------------

def read_key(path, check_hash=True):
    if check_hash:
        got = sha256(path)
        if got != KEY_SHA256:
            raise SystemExit(f"key SHA-256 {got} differs from the prereg's {KEY_SHA256}")
    key = {}
    for line in Path(path).read_text().splitlines():
        run, lab = line.split("\t")
        assert lab in ("CD", "HC") and run not in key, line
        key[run] = int(lab == "CD")
    return key


def confirm_covariates(work, runs):
    """(n, 2) [log n_taxa, log mapped pairs] in the order of `runs` (label-free)."""
    arr = np.load(work / f"{COHORT}_512.npy")
    order = (work / f"{COHORT}_runs.txt").read_text().split()
    assert list(order) == list(runs), "prediction runs differ from the mapped input's runs"
    qc = pd.read_csv(gc.ROOT / "results" / "w3" / "zhou_qc.csv").set_index("run")
    nt = (arr[:, :, 1] > 0).sum(1).astype(float)
    depth = qc.loc[list(runs), "mapped_pairs"].to_numpy(float)
    return np.c_[np.log(np.maximum(nt, 1)), np.log(np.maximum(depth, 1))]


def class_draws(y, n, seed):
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    return np.stack([np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] for _ in range(n)])


def aurocs(S, y, draws):
    """S (H, 2, n) -> point (H, 2) and per draw (n_draws, H, 2)."""
    H = S.shape[0]
    flat = S.reshape(H * 2, -1)
    point = auroc_rows(y, flat).reshape(H, 2)
    boot = np.stack([auroc_rows(y[d], flat[:, d]) for d in draws]).reshape(len(draws), H, 2)
    return point, boot


def ci(v):
    return [float(x) for x in np.percentile(v, [2.5, 97.5])]


def estimands(A, bodies, seeds):
    """From AUROC (..., H, 2) of one head type's rows: Delta(pre120) per seed and mean Delta(ens) per seed."""
    dl = A[..., 1] - A[..., 0]
    S = sorted(set(seeds.tolist()))
    pre = np.stack([dl[..., (bodies == "pre120") & (seeds == s)][..., 0] for s in S], -1)
    ens = np.stack([dl[..., (bodies != "pre120") & (seeds == s)].mean(-1) for s in S], -1)
    single = np.stack([dl[..., (bodies == f"ens{s % 10 + 1}") & (seeds == s)][..., 0] for s in S], -1)
    return pre, ens, single


def analyse(y, heads, bodies, seeds, S, X, n_boot):
    """Every estimand and the decisions for one analysis population. Returns (result dict, per-body rows)."""
    draws = class_draws(y, n_boot, BOOT_SEED)
    result, rows, est = {"n_cd": int((y == 1).sum()), "n_hc": int((y == 0).sum())}, [], {}
    for h in HEADS:
        sel = heads == h
        A, Ab = aurocs(S[sel], y, draws)
        b, s = bodies[sel], seeds[sel]
        pre, ens, single = estimands(A, b, s)
        bpre, bens, bsingle = estimands(Ab, b, s)
        D, bD = pre.mean() - ens.mean(), bpre.mean(-1) - bens.mean(-1)
        Ds, bDs = pre.mean() - single.mean(), bpre.mean(-1) - bsingle.mean(-1)
        # ensemble estimand: mean P(IBD) over ens1..10 per seed
        Sh = S[sel]
        ens_p = np.stack([Sh[(b != "pre120") & (s == k)].mean(0) for k in sorted(set(s.tolist()))])   # (S, 2, n)
        Ae, Aeb = aurocs(ens_p, y, draws)
        De, bDe = pre.mean() - (Ae[:, 1] - Ae[:, 0]).mean(), bpre.mean(-1) - (Aeb[..., 1] - Aeb[..., 0]).mean(-1)
        est[h] = bD
        result[h] = {"D": float(D), "D_ci": ci(bD), "mean_delta_pre": float(pre.mean()), "mean_delta_pre_ci":
                     ci(bpre.mean(-1)), "mean_delta_ens": float(ens.mean()), "mean_delta_ens_ci": ci(bens.mean(-1)),
                     "D_single": float(Ds), "D_single_ci": ci(bDs), "D_ensemble": float(De), "D_ensemble_ci": ci(bDe)}
        for body in w1.BODIES:
            m = b == body
            rows.append({"head": h, "body": body, "auroc_e1": float(A[m, 0].mean()), "auroc_e10": float(A[m, 1].mean()),
                         "e1_ci": ci(Ab[:, m, 0].mean(-1)), "e10_ci": ci(Ab[:, m, 1].mean(-1)),
                         "delta": float((A[m, 1] - A[m, 0]).mean()), "delta_ci": ci((Ab[:, m, 1] - Ab[:, m, 0]).mean(-1))})
    result["C_lr"] = {"value": float(result["pope_lr10x"]["D"] - result["pope"]["D"]),
                      "ci": ci(est["pope_lr10x"] - est["pope"])}
    sel = heads == "pope"
    A, Ab = aurocs(residualise(S[sel], X), y, draws)
    pre, ens, _ = estimands(A, bodies[sel], seeds[sel])
    bpre, bens, _ = estimands(Ab, bodies[sel], seeds[sel])
    Dr, bDr = pre.mean() - ens.mean(), bpre.mean(-1) - bens.mean(-1)
    result["residualised"] = {"D": float(Dr), "D_ci": ci(bDr), "auroc_e1_pre": float(A[bodies[sel] == "pre120", 0].mean()),
                              "auroc_e1_ens": float(A[bodies[sel] != "pre120", 0].mean())}
    result["M_cov"] = {"value": float(result["pope"]["D"] - Dr), "ci": ci(est["pope"] - bDr)}
    lo, hi = result["pope"]["D_ci"]
    h1 = "supported" if lo > 0 else "contradicted" if hi < 0 else "unresolved"
    reversal = h1 == "supported" and result["pope"]["mean_delta_pre"] > 0 and result["pope"]["mean_delta_ens"] < 0
    h2 = ("not read (H1 not supported)" if h1 != "supported" else
          "supported" if result["C_lr"]["ci"][1] < 0 else "not supported")
    h3 = ("not read (H1 not supported)" if h1 != "supported" else
          "supported" if result["M_cov"]["ci"][0] > 0 else "not supported")
    result["decision"] = {"H1": h1, "reversal": bool(reversal), "H2": h2, "H3": h3}
    return result, rows


def join(work, key_path, check_hash=True, n_boot=N_BOOT):
    pred_path = work / "w4_predictions.npz"
    committed = out("predictions.sha256").read_text().split()[0]
    if check_hash and sha256(pred_path) != committed:
        raise SystemExit("predictions changed since their SHA-256 was recorded")
    key = read_key(key_path, check_hash)
    z = np.load(pred_path)
    runs = z["runs"].astype(str)
    missing = [r for r in runs if r not in key]
    assert not missing, f"{len(missing)} scored runs are not in the key: {missing[:5]}"
    y = np.array([key[r] for r in runs])
    X = confirm_covariates(work, runs)
    mapped = np.exp(X[:, 1])
    deep = mapped >= SENSITIVITY_FLOOR - 0.5
    retention = {lab: {"key": sum(v == k for v in key.values()), "after_qc": int((y == k).sum()),
                       f"at_{SENSITIVITY_FLOOR}": int(((y == k) & deep).sum())} for lab, k in (("CD", 1), ("HC", 0))}
    result = {"retention": retention, "n_boot": n_boot, "boot_seed": BOOT_SEED}
    if min(retention["CD"]["after_qc"], retention["HC"]["after_qc"]) < MIN_PER_CLASS:
        result["feasibility"] = f"fewer than {MIN_PER_CLASS} persons in a class after QC: no estimands reported"
        out("confirm_result.json").write_text(json.dumps(result, indent=2))
        print(result["feasibility"])
        return result
    args = (z["heads"].astype(str), z["bodies"].astype(str), z["seeds"], z["scores"])
    result["primary"], rows = analyse(y, *args, X, n_boot)
    pd.DataFrame(rows).to_csv(out("confirm_bodies.csv"), index=False)
    if min(retention["CD"][f"at_{SENSITIVITY_FLOOR}"], retention["HC"][f"at_{SENSITIVITY_FLOOR}"]) >= MIN_PER_CLASS:
        h, b, s, S = args
        result[f"sensitivity_floor_{SENSITIVITY_FLOOR}"], _ = analyse(y[deep], h, b, s, S[..., deep], X[deep], n_boot)
    out("confirm_result.json").write_text(json.dumps(result, indent=2))
    p = result["primary"]
    print(json.dumps(p["decision"]), f"D = {p['pope']['D']:+.3f} {p['pope']['D_ci']}")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["score", "join"])
    ap.add_argument("--work", type=Path, default=DEFAULT_WORK)
    ap.add_argument("--seeds", type=int, default=len(gc.G["g2"]["seeds"]))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--key", type=Path)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--no-hash-check", action="store_true", help="synthetic tests only")
    a = ap.parse_args()
    work = a.work.expanduser()
    if a.step == "score":
        score(work, list(range(a.seeds)), a.jobs)
    else:
        if a.key is None:
            ap.error("join needs --key")
        join(work, a.key, check_hash=not a.no_hash_check, n_boot=a.n_boot)


if __name__ == "__main__":
    main()
