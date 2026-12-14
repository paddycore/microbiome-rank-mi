"""Week 2 (EXPLORATORY, not pre-registered): which part of Pope's fine-tuning moves the disease direction onto PC1?

Week 1 found that the fine-tuned bodies hold the AGP disease direction (dmu = mean IBD − mean control) on PC1 with
4-14x the variance it has in pre120 (where it sits on PC8), at about the same separation. Heads learn a high-variance
direction faster, and that speed difference is what the epoch-1-vs-10 statistic D picks up. G0 item 2 showed that
the transformer blocks of all ten fine-tuned bodies equal pre120's: fine-tuning changed only the embedding layer.
That layer has four parts, so a component swap can say which one does it:

  groups   proj  embeddings_project (weight, bias)     pos  embeddings.position_embeddings
           tt    embeddings.token_type_embeddings      ln   embeddings.LayerNorm (weight, bias)
  hybrids  add_<g>_ens<i>  pre120 with group g taken from ens<i> (is g sufficient?)
           rem_<g>_ens<i>  ens<i> with group g put back to pre120's (is g necessary?)

For every hybrid: [CLS] hidden states at every layer for all cohorts (as in the E5 cache), the geometry of the
disease direction per layer on the AGP training rows, and Pope's head (lr 0.01, 10 paired seeds, epochs 1 and 10) on
layer 5, giving D(pre120 vs hybrid) with a patient-bootstrap CI. Checks: every parameter that differs between
pre120 and ens<i> belongs to one of the four groups (the unused word-embedding matrix and buffers aside), and the
hybrid with all four groups reproduces ens<i>'s cached states.

    python src/w2_swap.py --extract            # ~2 min per hybrid on an 8-core laptop (24 hybrids by default)
    python src/w2_swap.py --heads --jobs 6     # ~3 min
    python src/w2_swap.py --analyze            # -> results/mech/w2_*, figures/fig_w2_swap.png
"""
import argparse
import copy
import json
import time
from datetime import datetime
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

import gates_common as gc
import pope_model as pm
import w1_mechanism as w1
from e5b_head import predict_ibd, train_head
from gate_eval import auroc_rows, boot_auroc_rows, patient_means, patient_resamples, patient_table

GROUPS = {"proj": ("embeddings_project.",), "pos": ("embeddings.position_embeddings.",),
          "tt": ("embeddings.token_type_embeddings.",), "ln": ("embeddings.LayerNorm.",)}
IGNORED = ("embeddings.word_embeddings.", "embeddings.position_ids", "embeddings.token_type_ids")
DEFAULT_ENS = [1, 2, 3]
N_LAYERS = 6
TEST_SETS = w1.TEST_SETS


def group_of(k):
    for g, prefixes in GROUPS.items():
        if k.startswith(prefixes):
            return g
    return None


@lru_cache(maxsize=None)
def state_dicts():
    pre = pm.load_encoder().state_dict()
    ens = {f"ens{i}": pm.load_classifier(d).electra.state_dict() for i, d in enumerate(pm.ensemble_dirs(), start=1)}
    return {"pre120": pre, **ens}


def specs(ens_ids, directions):
    """{hybrid name: (base body, donor body, groups taken from the donor)}."""
    out = {}
    for i in ens_ids:
        for g in GROUPS:
            if "add" in directions:
                out[f"add_{g}_ens{i}"] = ("pre120", f"ens{i}", (g,))
            if "rem" in directions:
                out[f"rem_{g}_ens{i}"] = (f"ens{i}", "pre120", (g,))
    return out


def hybrid(base, donor, groups):
    sds = state_dicts()
    sd = {k: (sds[donor][k] if group_of(k) in groups else v).clone() for k, v in sds[base].items()}
    enc = copy.deepcopy(template())
    enc.load_state_dict(sd)
    return enc.eval()


@lru_cache(maxsize=None)
def template():
    return pm.load_encoder()


def param_check(ens_ids):
    """Every parameter that differs between pre120 and ens<i> must fall in one of the groups."""
    sds = state_dicts()
    rows = []
    for i in ens_ids:
        e = sds[f"ens{i}"]
        for k, v in sds["pre120"].items():
            if k.startswith(IGNORED) or torch.equal(v, e[k]):
                continue
            rows.append({"ens": f"ens{i}", "param": k, "group": group_of(k),
                         "rel_l2": float(2 * torch.linalg.norm((v - e[k]).float()) /
                                         (torch.linalg.norm(v.float()) + torch.linalg.norm(e[k].float()) + 1e-12))})
    t = pd.DataFrame(rows, columns=["ens", "param", "group", "rel_l2"])
    return t, bool(t.group.notna().all())


# --- extraction --------------------------------------------------------------------------------------------------

def state_file(name, cohort):
    return gc.heavy_path(f"w2_{name}_{cohort}.npz")


@lru_cache(maxsize=None)
def token_ids(cohort):
    arr = np.load(gc.PROCESSED / gc.G["risk_samples"]) if cohort == "risk" else pm.load_cohort(cohort)[0]
    return pm.pope_order(arr)[0]


def reproduction_check(i):
    """The hybrid with all four groups from ens<i> must give ens<i>'s cached HMP2 states (float16 tolerance as G0)."""
    enc = hybrid("pre120", f"ens{i}", tuple(GROUPS))
    cls, _ = pm.all_layer_features(enc, token_ids("hmp2"), pm.input_table())
    ref = gc.cached_states(f"ens{i}", "hmp2")[0]
    gc.cached_states.cache_clear()
    tol = 1e-4 + 2.0 ** -10 * np.abs(ref)
    d = np.abs(cls - ref)
    return {"ens": f"ens{i}", "max_abs_diff": float(d.max()), "worst_ratio": float((d / tol).max()),
            "pass": bool((d <= tol).all())}


def extract(ens_ids, directions):
    torch.set_num_threads(max(1, torch.get_num_threads()))
    table = pm.input_table()
    checks, (params, covered) = [], param_check(ens_ids)
    for i in ens_ids:
        checks.append(reproduction_check(i))
        print(f"check ens{i}: {checks[-1]}", flush=True)
    for name, (base, donor, groups) in specs(ens_ids, directions).items():
        enc = None
        for c in gc.COHORTS:
            path = state_file(name, c)
            if path.exists():
                continue
            if enc is None:
                enc = hybrid(base, donor, groups)
            t0 = time.time()
            cls, _ = pm.all_layer_features(enc, token_ids(c), table)
            np.savez_compressed(path, cls=cls.astype(np.float16))
            print(f"{name:16s} {c:8s} n={len(cls):5d} {time.time() - t0:5.0f}s", flush=True)
    params.to_csv(w1.out("w2_param_diff.csv"), index=False)
    w1.out("w2_checks.json").write_text(json.dumps({"all_differing_params_in_groups": covered,
                                                    "reproduction": checks}, indent=2))


# --- features ----------------------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def states(name, cohort):
    """[CLS] at every layer (n, 6, 200) float32 for a body (E5 cache) or a hybrid (w2 cache)."""
    if name in w1.BODIES:
        x = gc.cached_states(name, cohort)[0].copy()
        gc.cached_states.cache_clear()
        return x
    return np.load(state_file(name, cohort))["cls"].astype(np.float32)


@lru_cache(maxsize=None)
def layer5(name, cohort):
    x = np.ascontiguousarray(states(name, cohort)[:, gc.G["g2"]["layer"]])
    states.cache_clear()
    return x


def sets_for(name):
    tr, _ = gc.agp_split()
    sets = {}
    for s in gc.EVAL_SETS:
        cohort, rows = gc.set_rows(s)
        sets[s] = layer5(name, cohort)[rows]
    return layer5(name, "agp_ibd")[tr], gc.labels("agp_ibd")[tr], sets


def direction_metrics(X, y):
    """Geometry of the disease direction dmu = mean(X | IBD) - mean(X | control) in the rows X."""
    X = X.astype(np.float64)
    C = np.cov(X, rowvar=False)
    lam, U = np.linalg.eigh(C)
    lam, U = lam[::-1].clip(0), U[:, ::-1]
    dmu = X[y == 1].mean(0) - X[y == 0].mean(0)
    nd = np.linalg.norm(dmu)
    dh = dmu / nd
    share = (U.T @ dh) ** 2
    v = float(dh @ C @ dh)
    return {"var_dmu": v, "var_rel": v / lam.mean(), "pc_dmu": int(share.argmax()) + 1, "share_pc1": float(share[0]),
            "share_top5": float(share[:5].sum()), "norm_dmu": float(nd), "sep": float(nd / np.sqrt(v)),
            "rms": float(np.sqrt(lam.sum())), "pr": float(lam.sum() ** 2 / (lam ** 2).sum()),
            "top_frac": float(lam[0] / lam.sum()), "mean_norm": float(np.linalg.norm(X.mean(0)))}


def geometry(models):
    tr, _ = gc.agp_split()
    y = gc.labels("agp_ibd")[tr]
    rows = []
    for m in models:
        S = states(m, "agp_ibd")[tr]
        for layer in range(S.shape[1]):
            rows.append({"model": m, "layer": layer, **direction_metrics(S[:, layer], y)})
        states.cache_clear()
    return pd.DataFrame(rows)


# --- heads -------------------------------------------------------------------------------------------------------

def run_head(name, seed):
    torch.set_num_threads(1)
    Xtr, ytr, sets = sets_for(name)
    scores = {k: np.empty((2, len(v)), dtype=np.float32) for k, v in sets.items()}

    def record(epoch, h):
        if epoch in (w1.E1, w1.E10):
            for k, v in sets.items():
                scores[k][int(epoch == w1.E10)] = predict_ibd(h, v)

    train_head(Xtr, ytr, w1.HEADS["pope"], seed, on_epoch=record)          # paired: torch seed = seed
    return scores


def models_for(ens_ids, directions):
    return ["pre120"] + [f"ens{i}" for i in ens_ids] + list(specs(ens_ids, directions))


def heads(ens_ids, directions, seeds, jobs):
    models = models_for(ens_ids, directions)
    grid = [(m, s) for m in models for s in seeds]
    import w2_swap as me      # by reference, so each worker keeps its feature cache
    res = Parallel(n_jobs=jobs)(delayed(me.run_head)(m, s) for m, s in grid)
    arrays = {"models": np.array([m for m, _ in grid]), "seeds": np.array([s for _, s in grid])}
    for k in gc.EVAL_SETS:
        arrays[k] = np.stack([r[k] for r in res])
    np.savez_compressed(gc.heavy_path("w2_scores.npz"), **arrays)
    print(f"{datetime.now():%H:%M:%S} {len(grid)} heads", flush=True)


def d_table(n_boot):
    z = np.load(gc.heavy_path("w2_scores.npz"))
    models = list(dict.fromkeys(z["models"].astype(str)))
    seeds = sorted(set(z["seeds"].tolist()))
    idx = {(str(m), int(s)): i for i, (m, s) in enumerate(zip(z["models"], z["seeds"]))}
    M, S = len(models), len(seeds)
    rows = []
    for st in TEST_SETS + ["agp_holdout"]:
        y, g = gc.set_labels_groups(st)
        codes, plab = patient_table(y, g)
        X = z[st][[idx[(m, s)] for m in models for s in seeds]].astype(np.float64)        # (M*S, 2, n)
        pm_ = patient_means(X.reshape(-1, X.shape[-1]), codes, len(plab))
        A = auroc_rows(plab, pm_).reshape(M, S, 2)
        dl = A[..., 1] - A[..., 0]                                                       # (M, S)
        boot = None
        if st != "agp_holdout":
            draws = patient_resamples(plab, n_boot, gc.G["boot_seed"])
            Ab = boot_auroc_rows(pm_, plab, draws).reshape(-1, M, S, 2)
            boot = (Ab[..., 1] - Ab[..., 0]).mean(-1)                                    # (B, M)
        for j, m in enumerate(models):
            r = {"model": m, "set": st, "delta": float(dl[j].mean()), "sd_delta": float(dl[j].std(ddof=1)),
                 "auroc_e1": float(A[j, :, 0].mean()), "auroc_e10": float(A[j, :, 1].mean()),
                 "D_vs_pre120": float(dl[0].mean() - dl[j].mean())}
            if boot is not None and j > 0:
                r["ci_lo"], r["ci_hi"] = (float(v) for v in np.percentile(boot[:, 0] - boot[:, j], [2.5, 97.5]))
            rows.append(r)
    return pd.DataFrame(rows)


# --- report ------------------------------------------------------------------------------------------------------

def label(m):
    if m.startswith("add_"):
        return "+" + m.split("_")[1]
    if m.startswith("rem_"):
        return "ens−" + m.split("_")[1]
    return "pre120" if m == "pre120" else "ens"


def ens_of(m):
    return m.split("_")[-1] if m != "pre120" else None


ORDER = ["pre120"] + [f"+{g}" for g in GROUPS] + [f"ens−{g}" for g in GROUPS] + ["ens"]


def figure(geo, d, ens_ids):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    cols = dict(zip([f"ens{i}" for i in ens_ids], ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]))
    g5 = geo[geo.layer == gc.G["g2"]["layer"]].assign(lab=lambda t: t.model.map(label), ens=lambda t: t.model.map(ens_of))
    dd = d[d["set"] == "risk_ileum"].assign(lab=lambda t: t.model.map(label), ens=lambda t: t.model.map(ens_of))
    xs = {k: i for i, k in enumerate(ORDER)}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), facecolor=SURFACE)
    for ax in axes:
        ax.set_facecolor(SURFACE)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(INK2)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xticks(range(len(ORDER)), ORDER)
        ax.set_xlim(-0.5, len(ORDER) - 0.5)
        ax.axvline(0.5, color=GRID, lw=1)
        ax.axvline(4.5, color=GRID, lw=1)
        ax.axvline(8.5, color=GRID, lw=1)
    pre = g5[g5.model == "pre120"].var_dmu.iloc[0]
    axes[0].scatter([0], [pre], s=40, color=INK, zorder=3)
    for k, (e, c) in enumerate(cols.items()):
        q = g5[g5.ens == e]
        off = (k - (len(cols) - 1) / 2) * 0.14
        axes[0].scatter(q.lab.map(xs) + off, q.var_dmu, s=36, color=c, edgecolor=SURFACE, lw=1, zorder=3, label=e)
        r = dd[dd.ens == e]
        axes[1].errorbar(r.lab.map(xs) + off, r.D_vs_pre120, yerr=[r.D_vs_pre120 - r.ci_lo, r.ci_hi - r.D_vs_pre120],
                         fmt="o", ms=5, lw=1.4, color=c, mec=SURFACE, mew=1, label=e)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("variance along the disease direction (layer 5)", fontsize=8.5, color=INK2)
    axes[0].set_title("Where the disease direction sits", loc="left", fontsize=9.5, color=INK)
    axes[1].axhline(0, color=INK2, lw=0.8)
    axes[1].set_ylabel("D (pre120 vs model), RISK ileum", fontsize=8.5, color=INK2)
    axes[1].set_title("The epoch-1-vs-10 statistic", loc="left", fontsize=9.5, color=INK)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
    fig.suptitle("Week 2 (exploratory): component swap between pre120 and Pope's fine-tuned bodies", x=0.01,
                 ha="left", fontsize=11.5, color=INK, fontweight="bold")
    fig.text(0.01, 0.01, "+g: pre120 with group g from ens<i> (sufficient?). ens−g: ens<i> with group g back from "
             "pre120 (necessary?). Black: pre120. Bars: 95% CI from patient resamples.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    (gc.ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(gc.ROOT / "figures" / "fig_w2_swap.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def summary(geo, d, n_boot):
    chk = json.loads(w1.out("w2_checks.json").read_text())
    pdiff = pd.read_csv(w1.out("w2_param_diff.csv"))
    L = ["# Week 2 (EXPLORATORY): component swap", "",
         f"_Generated {datetime.now():%Y-%m-%d %H:%M} by `src/w2_swap.py`. Not pre-registered. [CLS] states; geometry "
         f"on the AGP training rows; Pope's head lr 0.01, paired seeds; D and 95% CI from {n_boot:,} patient "
         "resamples._", "", "## Checks", "",
         f"- Every parameter that differs between pre120 and the ens bodies is in a group: "
         f"**{chk['all_differing_params_in_groups']}**"]
    for r in chk["reproduction"]:
        L.append(f"- All four groups from {r['ens']} reproduce its cached HMP2 states: **{r['pass']}** "
                 f"(max |diff| {r['max_abs_diff']:.2e}, worst ratio to tolerance {r['worst_ratio']:.2f})")
    rl = pdiff.groupby(["group"]).rel_l2.agg(["mean", "max"]).reset_index()
    L += ["", "Relative L2 change per group (pre120 → ens; ||a − b|| / mean(||a||, ||b||)): " +
          "; ".join(f"{r.group} mean {r['mean']:.3f}, max {r['max']:.3f}" for _, r in rl.iterrows()), "",
          "## Geometry at layer 5", "",
          "| model | var along dmu | / mean eigenvalue | PC holding most of dmu | share on PC1 | separation | PR | "
          "top eigenvalue share | centred RMS |", "|---|---|---|---|---|---|---|---|---|"]
    g5 = geo[geo.layer == gc.G["g2"]["layer"]]
    for _, r in g5.iterrows():
        L.append(f"| {r.model} | {r.var_dmu:.3g} | {r.var_rel:.1f} | {r.pc_dmu} | {r.share_pc1:.3f} | {r.sep:.3f} | "
                 f"{r.pr:.1f} | {r.top_frac:.3f} | {r.rms:.3g} |")
    L += ["", "## Variance along the disease direction, by layer (0 = after embeddings_project)", "",
          "| model | " + " | ".join(f"L{l}" for l in range(N_LAYERS)) + " |", "|---|" + "---|" * N_LAYERS]
    for m, g in geo.groupby("model", sort=False):
        g = g.set_index("layer")
        L.append(f"| {m} | " + " | ".join(f"{g.loc[l, 'var_dmu']:.3g} (PC{g.loc[l, 'pc_dmu']})" for l in range(N_LAYERS)) + " |")
    L += ["", "## D (pre120 vs model) and Δ per model", "",
          "| model | " + " | ".join(f"D {gc.SET_NAMES[s]}" for s in TEST_SETS) + " | Δ HMP2 | Δ RISK ileum | "
          "AGP hold-out AUROC e1 / e10 |", "|---|" + "---|" * (len(TEST_SETS) + 3)]
    for m, g in d.groupby("model", sort=False):
        g = g.set_index("set")
        dcells = " | ".join("—" if m == "pre120" else
                            f"{g.loc[s, 'D_vs_pre120']:+.3f} [{g.loc[s, 'ci_lo']:+.3f}, {g.loc[s, 'ci_hi']:+.3f}]"
                            for s in TEST_SETS)
        L.append(f"| {m} | {dcells} | {g.loc['hmp2', 'delta']:+.3f} | {g.loc['risk_ileum', 'delta']:+.3f} | "
                 f"{g.loc['agp_holdout', 'auroc_e1']:.3f} / {g.loc['agp_holdout', 'auroc_e10']:.3f} |")
    L += ["", "![Week 2](../../figures/fig_w2_swap.png)", ""]
    w1.out("w2_summary.md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--heads", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--ens", type=int, nargs="+", default=DEFAULT_ENS)
    ap.add_argument("--directions", nargs="+", default=["add", "rem"], choices=["add", "rem"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=len(gc.G["g2"]["seeds"]))
    ap.add_argument("--n-boot", type=int, default=gc.G["n_boot"])
    a = ap.parse_args()
    if a.extract:
        extract(a.ens, a.directions)
    if a.heads:
        heads(a.ens, a.directions, list(range(a.seeds)), a.jobs)
    if a.analyze:
        models = models_for(a.ens, a.directions)
        geo = geometry(models)
        geo.to_csv(w1.out("w2_geometry.csv"), index=False)
        d = d_table(a.n_boot)
        d.to_csv(w1.out("w2_d.csv"), index=False)
        figure(geo, d, a.ens)
        summary(geo, d, a.n_boot)
        print(w1.out("w2_summary.md").read_text())


if __name__ == "__main__":
    main()
