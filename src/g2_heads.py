"""Gate 2: is E5b's flip between head epoch 1 and 10 real? Multi-seed, patient-level (prereg/gates_v1.md).

E5b (one run per seed, sample-level): training Pope's head longer RAISED HMP2 AUROC on the pretrained body and
LOWERED it on Pope's fine-tuned bodies. GPT's Idea A rests on that flip.

Design
  models    Pretrained = pre120; IBD-adapted = Pope's fine-tuned bodies. Primary design: seed s trains on ens{s+1}
            (the 10 shipped models); sensitivity design "fixed": ens1 for every seed.
  heads     exactly E5b's Pope recipe (config e5b.pope: MLP head, MSE on softmax, weighted sampler, SGD lr 0.01
            momentum 0.9, batch 32, dropout 0.2, N(0, 0.02) init) on the cached layer-5 [CLS]; torch.manual_seed(s)
            fixes init and batch order, the same s for both models (paired heads)
  training  AGP-IBD outside the hold-out fold (grouped by inferred subject); 20 epochs; every epoch scored
  sets      HMP2 (primary), Halfvarson, RISK ileum, RISK rectum (secondary), AGP-IBD hold-out (in-domain)
  stats     Delta = patient-level AUROC(epoch 10) - AUROC(epoch 1) per seed; D = mean Delta(Pretrained) - mean
            Delta(IBD-adapted); 95% CI from 2,000 patient resamples, the seed average taken inside each resample
  saved     every head's scores and weights at every epoch (git-ignored heavy dir) and its effective linear direction w_t
            = mean input gradient of the logit margin over the training rows (results/gates/g2_wt.npz; G3 part c)

    python src/g2_heads.py --train     # about 5 min on a laptop CPU
    python src/g2_heads.py --report    # -> results/gates/g2_*.csv, g2_summary.json
"""
import argparse
import json
from dataclasses import replace
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

import gates_common as gc
from e5b_head import POPE, predict_ibd, train_head
from gate_eval import (auroc_rows, boot_auroc_rows, boot_sample_auroc_rows, patient_means, patient_resamples,
                       patient_table)

G2 = gc.G["g2"]
SEEDS = G2["seeds"]
EPOCHS = G2["epochs"]
E1, E10 = G2["delta_epochs"]
CFG = replace(POPE, epochs=EPOCHS)
PRIMARY_SET = "hmp2"


def runs(design):
    """[(model key, body, seed)] for one design. Model key is 'pre' or 'ibd'."""
    return [("pre", gc.PRETRAINED, s) for s in SEEDS] + [("ibd", gc.adapted_body(s, design), s) for s in SEEDS]


def all_runs():
    seen, out = set(), []
    for d in ("primary", "fixed"):
        for _, body, s in runs(d):
            if (body, s) not in seen:
                seen.add((body, s))
                out.append((body, s))
    return out


def effective_direction(head, X):
    """Mean over rows of d(logit_IBD - logit_ctrl)/dx, dropout off."""
    head.eval()
    x = torch.as_tensor(X, dtype=torch.float32).requires_grad_(True)
    z = head(x)
    (g,) = torch.autograd.grad((z[:, 1] - z[:, 0]).sum(), x)
    return g.mean(0).numpy()


def transformed_sets(body, transform):
    """(X_train, y_train, {set: X}) for one body after `transform` (fitted on X_train): a callable
    fit(X_train) -> apply, or None for raw features."""
    tr, _ = gc.agp_split()
    Xtr = gc.last_cls(body, "agp_ibd")[tr]
    ytr = gc.labels("agp_ibd")[tr]
    sets = {name: gc.set_features(body, name) for name in gc.EVAL_SETS}
    if transform is not None:
        f = transform(Xtr)
        Xtr, sets = f(Xtr), {k: f(v) for k, v in sets.items()}
    return Xtr.astype(np.float32), ytr, {k: v.astype(np.float32) for k, v in sets.items()}


def run_head(body, seed, transform=None, label_perm_seed=None, keep_weights=True):
    """Train one head for EPOCHS epochs; return scores {set: (EPOCHS+1, n)}, w (EPOCHS+1, d), weights."""
    torch.set_num_threads(1)
    Xtr, ytr, sets = transformed_sets(body, transform)
    if label_perm_seed is not None:
        ytr = np.random.default_rng(label_perm_seed).permutation(ytr)
    scores = {k: np.empty((EPOCHS + 1, len(v)), dtype=np.float32) for k, v in sets.items()}
    w = np.empty((EPOCHS + 1, Xtr.shape[1]), dtype=np.float32)
    weights = []

    def record(epoch, head):
        for k, v in sets.items():
            scores[k][epoch] = predict_ibd(head, v)
        w[epoch] = effective_direction(head, Xtr)
        if keep_weights:
            weights.append(np.concatenate([p.detach().reshape(-1).numpy() for p in head.parameters()]))

    train_head(Xtr, ytr, CFG, seed, on_epoch=record)
    return scores, w, (np.stack(weights) if keep_weights else None)


def train(jobs):
    todo = all_runs()
    out = Parallel(n_jobs=jobs, verbose=5)(delayed(run_head)(b, s) for b, s in todo)
    arrays = {"bodies": np.array([b for b, _ in todo]), "seeds": np.array([s for _, s in todo])}
    for k in gc.EVAL_SETS:
        arrays[f"{k}_p"] = np.stack([o[0][k] for o in out])
    np.savez_compressed(gc.heavy_path("g2_scores.npz"), **arrays)
    np.savez_compressed(gc.out_path("g2_wt.npz"), bodies=arrays["bodies"], seeds=arrays["seeds"],
                        w=np.stack([o[1] for o in out]))
    np.savez_compressed(gc.heavy_path("g2_head_weights.npz"), bodies=arrays["bodies"], seeds=arrays["seeds"],
                        weights=np.stack([o[2] for o in out]))
    # rule 2 of the pre-registration: heads trained on permuted AGP labels must score ~0.5
    ctrl = Parallel(n_jobs=jobs)(delayed(run_head)(b, s, None, 100 + s, False)
                                 for b in (gc.PRETRAINED, gc.ADAPTED[0]) for s in range(3))
    rows = []
    for (b, s), o in zip([(b, s) for b in (gc.PRETRAINED, gc.ADAPTED[0]) for s in range(3)], ctrl):
        for k in ("agp_holdout", PRIMARY_SET):
            y, g = gc.set_labels_groups(k)
            codes, plab = patient_table(y, g)
            rows.append({"body": b, "seed": s, "set": k, "epoch": E10,
                         "patient_auroc": float(auroc_rows(plab, patient_means(o[0][k][E10], codes, len(plab)))[0])})
    pd.DataFrame(rows).to_csv(gc.out_path("g2_permuted_label_heads.csv"), index=False)


def load_scores(path=None):
    z = np.load(path or gc.heavy_path("g2_scores.npz"))
    index = {(str(b), int(s)): i for i, (b, s) in enumerate(zip(z["bodies"], z["seeds"]))}
    return z, index


def stack_runs(z, index, set_name, design):
    """(pre (S, E+1, n), ibd (S, E+1, n)) score arrays for one set and design."""
    r = runs(design)
    pre = np.stack([z[f"{set_name}_p"][index[(b, s)]] for m, b, s in r if m == "pre"])
    ibd = np.stack([z[f"{set_name}_p"][index[(b, s)]] for m, b, s in r if m == "ibd"])
    return pre, ibd


def d_statistic(pre, ibd, y, groups, n_boot=None, seed=None, level="patient"):
    """D = mean_s Delta_pre - mean_s Delta_ibd with Delta = AUROC(E10) - AUROC(E1), and its cluster-bootstrap CI.

    pre, ibd: (S, E+1, n) scores. level "patient" scores each patient by its mean score; "sample" keeps samples
    (the bootstrap still resamples patients)."""
    n_boot = gc.G["n_boot"] if n_boot is None else n_boot
    seed = gc.G["boot_seed"] if seed is None else seed
    codes, plab = patient_table(y, groups)
    P = len(plab)
    S = len(pre)
    M = np.concatenate([pre[:, [E1, E10]], ibd[:, [E1, E10]]]).reshape(-1, pre.shape[-1])  # (2S*2, n)
    draws = patient_resamples(plab, n_boot, seed)
    if level == "patient":
        pm_ = patient_means(M, codes, P)
        point = auroc_rows(plab, pm_)
        boot = boot_auroc_rows(pm_, plab, draws)
    else:
        point = auroc_rows(np.asarray(y), M)
        boot = boot_sample_auroc_rows(M, np.asarray(y), codes, P, draws)

    def D_of(a):
        a = a.reshape(*a.shape[:-1], 2 * S, 2)
        delta = a[..., 1] - a[..., 0]
        return delta[..., :S].mean(-1) - delta[..., S:].mean(-1), delta

    D, delta = D_of(point)
    Db, _ = D_of(boot)
    lo, hi = np.percentile(Db, [2.5, 97.5])
    return {"D": float(D), "ci_lo": float(lo), "ci_hi": float(hi),
            "delta_pre": delta[:S].tolist(), "delta_ibd": delta[S:].tolist(),
            "mean_delta_pre": float(delta[:S].mean()), "mean_delta_ibd": float(delta[S:].mean()),
            "auroc_e1_pre": float(point.reshape(2 * S, 2)[:S, 0].mean()),
            "auroc_e10_pre": float(point.reshape(2 * S, 2)[:S, 1].mean()),
            "auroc_e1_ibd": float(point.reshape(2 * S, 2)[S:, 0].mean()),
            "auroc_e10_ibd": float(point.reshape(2 * S, 2)[S:, 1].mean()),
            "n_patients": P, "n_pos_patients": int(plab.sum()), "n_samples": int(len(y)), "level": level,
            "n_boot": n_boot}


def verdict(st):
    """Pre-registered G2 rule on one D statistic (order: full, partial, inconclusive, fail)."""
    excludes0 = st["ci_lo"] > 0 or st["ci_hi"] < 0
    half = (st["ci_hi"] - st["ci_lo"]) / 2
    n_pre_up = int(np.sum(np.array(st["delta_pre"]) > 0))
    n_ibd_down = int(np.sum(np.array(st["delta_ibd"]) < 0))
    need = int(np.ceil(0.8 * len(st["delta_pre"])))
    if excludes0 and st["D"] >= 0.10 and n_pre_up >= need and n_ibd_down >= need:
        v = "full pass"
    elif excludes0:
        v = "partial pass" + (" (D < 0: reversed)" if st["D"] < 0 else "")
    elif half > 0.15:
        v = "inconclusive"
    else:
        v = "fail"
    return {"verdict": v, "ci_excludes_0": excludes0, "ci_half_width": half, "seeds_pre_delta_gt0": n_pre_up,
            "seeds_ibd_delta_lt0": n_ibd_down}


def curves(z, index, design="primary"):
    """Seed-mean patient AUROC per epoch with a 95% patient-bootstrap band, per set and model."""
    rows = []
    for k in gc.EVAL_SETS:
        y, g = gc.set_labels_groups(k)
        codes, plab = patient_table(y, g)
        draws = patient_resamples(plab, gc.G["n_boot"], gc.G["boot_seed"])
        for name, arr in zip(("Pretrained", "IBD-adapted"), stack_runs(z, index, k, design)):
            S, E, n = arr.shape
            pm_ = patient_means(arr.reshape(S * E, n), codes, len(plab))
            point = auroc_rows(plab, pm_).reshape(S, E)
            boot = boot_auroc_rows(pm_, plab, draws).reshape(len(draws), S, E).mean(1)
            samp = auroc_rows(y, arr.reshape(S * E, n)).reshape(S, E)
            lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
            for e in range(E):
                rows.append({"set": k, "model": name, "epoch": e, "patient_auroc": point[:, e].mean(),
                             "lo": lo[e], "hi": hi[e], "seed_min": point[:, e].min(), "seed_max": point[:, e].max(),
                             "sample_auroc": samp[:, e].mean()})
    return pd.DataFrame(rows)


def report():
    z, index = load_scores()
    res, seed_rows = {}, []
    for design in ("primary", "fixed"):
        for k in gc.EVAL_SETS:
            y, g = gc.set_labels_groups(k)
            pre, ibd = stack_runs(z, index, k, design)
            for level in ("patient", "sample"):
                st = d_statistic(pre, ibd, y, g, level=level)
                res[f"{design}/{k}/{level}"] = {**st, **verdict(st)}
    cur = curves(z, index)
    cur.to_csv(gc.out_path("g2_curves.csv"), index=False)
    main = res[f"primary/{PRIMARY_SET}/patient"]
    summary = {"verdict": main["verdict"], "primary": main,
               "cohort_specific": None, "all": res,
               "permuted_label_heads": pd.read_csv(gc.out_path("g2_permuted_label_heads.csv"))
               .groupby("set").patient_auroc.mean().to_dict(),
               "timestamp": datetime.now().isoformat(timespec="seconds")}
    sec = {k: res[f"primary/{k}/patient"] for k in ("hv", "risk_ileum", "risk_rectum")}
    if main["verdict"] in ("full pass", "partial pass"):
        summary["cohort_specific"] = not any(s["ci_excludes_0"] and s["D"] > 0 for s in sec.values())
    pd.DataFrame([{"key": k, **{c: v[c] for c in ("D", "ci_lo", "ci_hi", "mean_delta_pre", "mean_delta_ibd",
                                                   "auroc_e1_pre", "auroc_e10_pre", "auroc_e1_ibd", "auroc_e10_ibd",
                                                   "verdict", "seeds_pre_delta_gt0", "seeds_ibd_delta_lt0",
                                                   "n_patients", "n_samples")}} for k, v in res.items()]) \
        .to_csv(gc.out_path("g2_d.csv"), index=False)
    gc.out_path("g2_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: (v["D"], v["ci_lo"], v["ci_hi"], v["verdict"]) for k, v in res.items()}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    if a.train:
        train(a.jobs)
    if a.report:
        report()


if __name__ == "__main__":
    main()
