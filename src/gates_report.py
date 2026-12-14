"""Figures and the one-page summary of the gate checks: results/gates/gates_summary.md and figures/fig_g*.png.

Reads results/gates/g{0,1,2,3}_summary.json and the CSVs next to them; computes nothing new.

    python src/gates_report.py
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import gates_common as gc

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
MODEL_COLORS = {"Pretrained": "#2a78d6", "IBD-adapted": "#eb6834"}                       # validated, light mode
COND_COLORS = {"C1": "#2a78d6", "C2": "#eb6834", "C3": "#1baf7a", "C4": "#eda100"}     # validated, adjacent (lines)
COND_NAMES = {"C1": "C1 trained (pre120)", "C2": "C2 random", "C3": "C2 + shuffled GloVe",
              "C4": "C2 + Gaussian taxa", "C5": "C5 mean GloVe, no encoder"}
TARGET_NAMES = {"log_ntaxa": "log richness (taxa seen)", "log_depth": "log read depth",
                "log_depth_resid": "log depth | richness"}
FIG = gc.ROOT / "figures"


def load(name):
    p = gc.out_path(name)
    return json.loads(p.read_text()) if p.exists() else None


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def end_label(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points", fontsize=7.5, color=INK, va="center")
    ax.scatter([x], [y], s=40, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=4)


def fig_g1():
    p = pd.read_csv(gc.out_path("g1_probes.csv"))
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), sharex=True, sharey=True, facecolor=SURFACE)
    for i, pooling in enumerate(("cls", "mean")):
        for j, t in enumerate(TARGET_NAMES):
            ax = axes[i, j]
            style(ax)
            q = p[(p.pooling == pooling) & (p.target == t)]
            for c, color in COND_COLORS.items():
                r = q[q.cond == c].groupby("layer").r2.agg(["median", "min", "max"])
                if c != "C1":
                    ax.fill_between(r.index, r["min"], r["max"], color=color, alpha=0.15, lw=0)
                ax.plot(r.index, r["median"], color=color, lw=2)
                end_label(ax, r.index[-1], r["median"].iloc[-1], c, color)
            c5 = q[q.cond == "C5"].r2
            if len(c5):
                ax.scatter([0], c5, marker="D", s=40, color=INK2, zorder=4)
                ax.annotate("C5", (0, c5.iloc[0]), xytext=(-14, 0), textcoords="offset points", fontsize=7.5, color=INK)
            ax.axhline(0, color=INK2, lw=0.8, ls=(0, (4, 3)))
            ax.set_xticks(range(6), ["input", "L1", "L2", "L3", "L4", "L5"])
            ax.set_title(f"{TARGET_NAMES[t]}  ·  {'[CLS]' if pooling == 'cls' else 'mean pooling'}", loc="left",
                         fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel("cross-validated R²", fontsize=8.5, color=INK2)
    handles = [plt.Line2D([], [], color=col, lw=2) for col in COND_COLORS.values()] + \
              [plt.Line2D([], [], marker="D", color=INK2, lw=0)]
    fig.legend(handles, [COND_NAMES[c] for c in COND_COLORS] + [COND_NAMES["C5"]], loc="upper left", ncol=5,
               frameon=False, fontsize=8, bbox_to_anchor=(0.005, 0.955))
    fig.suptitle("G1: confounder probes by layer, trained vs truly random encoders", x=0.01, ha="left",
                 fontsize=11.5, color=INK, fontweight="bold")
    fig.text(0.01, 0.01, "Ridge, alpha by nested GroupKFold (by subject), E5's probe rows. Lines: median over 5 seeds "
             "(C2–C4), band min–max. Layer-0 [CLS] is the same vector for every sample, so its R² is 0 by construction.",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.91))
    fig.savefig(FIG / "fig_g1_random_init.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def fig_g2():
    cur = pd.read_csv(gc.out_path("g2_curves.csv"))
    sets = [s for s in ("hmp2", "hv", "risk_ileum", "risk_rectum", "agp_holdout") if s in set(cur.set)]
    fig, axes = plt.subplots(1, len(sets), figsize=(3.3 * len(sets), 3.6), sharey=True, facecolor=SURFACE)
    for ax, s in zip(np.atleast_1d(axes), sets):
        style(ax)
        for m, color in MODEL_COLORS.items():
            r = cur[(cur.set == s) & (cur.model == m)]
            ax.fill_between(r.epoch, r.lo, r.hi, color=color, alpha=0.15, lw=0)
            ax.plot(r.epoch, r.patient_auroc, color=color, lw=2)
            end_label(ax, r.epoch.iloc[-1], r.patient_auroc.iloc[-1], m, color)
        for e in gc.G["g2"]["delta_epochs"]:
            ax.axvline(e, color=GRID, lw=1, zorder=1)
        ax.axhline(0.5, color=INK2, lw=0.8, ls=(0, (4, 3)))
        ax.set_title(gc.SET_NAMES[s] + (" (primary)" if s == "hmp2" else ""), loc="left", fontsize=9.5, color=INK)
        ax.set_xlabel("epochs of head training", fontsize=8.5, color=INK2)
        ax.set_xlim(0, gc.G["g2"]["epochs"] + 4)
    np.atleast_1d(axes)[0].set_ylabel("patient-level AUROC", fontsize=8.5, color=INK2)
    fig.suptitle("G2: Pope's head recipe, 10 seeds per model, patient level", x=0.01, ha="left", fontsize=11.5,
                 color=INK, fontweight="bold")
    fig.text(0.01, 0.01, "Line: mean over seeds. Band: 95% CI of that mean from 2,000 patient resamples. Grey "
             "verticals: epochs 1 and 10 (Δ). IBD-adapted = Pope's fine-tuned bodies (seed s on ens s+1).",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    fig.savefig(FIG / "fig_g2_epochs.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def fig_g3(g3):
    if "D" not in g3:
        return
    d = pd.read_csv(gc.out_path("g3_d.csv"))
    rp = pd.read_csv(gc.out_path("g3_ridge_path.csv"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8), facecolor=SURFACE, gridspec_kw={"width_ratios": [1.2, 1]})
    style(a1)
    style(a2)
    q = d[d.set == "hmp2"].reset_index(drop=True)
    a1.errorbar(q.index, q.D, yerr=[q.D - q.ci_lo, q.ci_hi - q.D], fmt="o", color=MODEL_COLORS["Pretrained"],
                ms=7, lw=2, capsize=0, mec=SURFACE, mew=1.5)
    raw = q.D.iloc[0]
    for f, ls in ((0.3, (0, (2, 2))), (0.5, (0, (4, 3)))):
        a1.axhline(f * raw, color=INK2, lw=0.8, ls=ls)
        a1.annotate(f"{f}× D_raw", (len(q) - 0.6, f * raw), fontsize=7.5, color=INK2, va="center")
    a1.axhline(0, color=INK, lw=0.8)
    a1.set_xticks(q.index, q["transform"])
    a1.set_xlim(-0.5, len(q) + 0.2)
    a1.set_ylabel("D on HMP2 (patient level)", fontsize=8.5, color=INK2)
    a1.set_title("D under each transform (95% CI)", loc="left", fontsize=9.5, color=INK)
    med = rp.groupby(["model", "epoch"]).max_cos.median().reset_index()
    for m, color in MODEL_COLORS.items():
        r = med[med.model == m]
        a2.plot(r.epoch, r.max_cos, color=color, lw=2)
        end_label(a2, r.epoch.iloc[-1], r.max_cos.iloc[-1], m, color)
    a2.axhline(0.9, color=INK2, lw=0.8, ls=(0, (4, 3)))
    a2.axvline(10, color=GRID, lw=1)
    a2.set_xlim(1, gc.G["g2"]["epochs"] + 4)
    a2.set_xlabel("epoch", fontsize=8.5, color=INK2)
    a2.set_ylabel("max over C of cos(w_t, w_C)", fontsize=8.5, color=INK2)
    a2.set_title("Head direction vs L2 logistic-regression path", loc="left", fontsize=9.5, color=INK)
    fig.suptitle("G3: does feature geometry explain D?", x=0.01, ha="left", fontsize=11.5, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG / "fig_g3_whitening.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def fmt_ci(s):
    return f"{s['D']:+.3f} [{s['ci_lo']:+.3f}, {s['ci_hi']:+.3f}]"


def summary(g0, g1, g2, g3):
    L = ["# Gate checks G0–G3: results", "",
         "_Generated by `src/gates_report.py` from `results/gates/`. Criteria: `prereg/gates_v1.md` (tag `prereg-v1`)._", ""]
    if g0:
        L += ["## G0 — infrastructure", "", "| Item | Pass | Key result |", "|---|---|---|"]
        i1, i2, i3, i4, i5 = (g0.get(k, {}) for k in ("item1_hash", "item2_diff", "item3_subjects", "item4_cache",
                                                       "item5_evaluate"))
        L.append(f"| 1 checkpoint hashes | {i1.get('pass')} | {i1.get('n_checkpoints')} checkpoints; duplicates: "
                 f"{i1.get('duplicate_groups') or 'none'} |")
        L.append(f"| 2 Pretrained vs IBD-adapted | {i2.get('pass')} | 5 blocks identical in all 10: "
                 f"{i2.get('blocks_identical_all_10')}; differing: {', '.join(i2.get('params_differing_pre120_vs_ens', []))} |")
        L.append(f"| 3 patient grouping | {i3.get('pass')} | " + "; ".join(
            f"{r['cohort']} {r['id_type']} {r['n_subjects']} subj / {r['n_samples']}" for r in i3.get("cohorts", []))
                 + f"; AGP train∩hold-out subjects {i3.get('agp_subjects_in_both_train_and_holdout')} |")
        L.append(f"| 4 cache = model | {i4.get('pass')} | max abs diff {i4.get('max_abs_diff', float('nan')):.2e}, "
                 f"worst ratio to float16 tolerance {i4.get('worst_ratio', float('nan')):.2f} |")
        L.append(f"| 5 evaluate() | {i5.get('pass')} | {i5.get('unit_tests')}; permutation mean off 0.5 by "
                 f"≤ {i5.get('permutation_mean_max_dev_from_half', float('nan')):.3f} |")
        L.append("")
    if g1:
        L += ["## G1 — random init", "", f"**Verdict: {g1['overall']}** (median over C2 seeds, layer 5, [CLS])", "",
              "| Target | Verdict | R² C1 | median R² C2 | ratio | seeds rising L0→L5 | C3 | C4 | C5 |",
              "|---|---|---|---|---|---|---|---|---|"]
        for key, title in (("per_target", "[CLS]"), ("sensitivity_mean_pooling", "mean pooling (sensitivity)")):
            for t, r in g1[key].items():
                L.append(f"| {TARGET_NAMES[t]} · {title} | {r['verdict']} | {r['R2_C1_L5']:.3f} | "
                         f"{r['median_R2_C2_L5']:.3f} | {r['ratio']:.2f} | {r['seeds_rising_L0_to_L5']}/5 | "
                         f"{r['median_R2_C3_L5']:.3f} | {r['median_R2_C4_L5']:.3f} | {r['R2_C5']:.3f} |")
        gl = g1["glove_check"]
        L += ["", f"GloVe check: in-domain patient AUROC C3 − C2 = {gl['C3_minus_C2']:+.3f} "
              f"(within ±0.02: {gl['within_0.02']}). Rule 2: permuted-target R² ≤ {g1['rule2_permuted_target_max_r2']:.3f}.",
              "", "Random-feature baseline (C2, median over seeds, patient-level AUROC): " + ", ".join(
                  f"{k} {v['patient_auroc']:.3f}" for k, v in g1["random_feature_baseline_C2"].items()), "",
              "![G1](../../figures/fig_g1_random_init.png)", ""]
    if g2:
        p = g2["primary"]
        L += ["## G2 — E5b flip, 10 seeds, patient level", "", f"**Verdict: {g2['verdict']}** (HMP2, primary design)",
              "", "| Design / set / level | D [95% CI] | mean Δ Pretrained | mean Δ IBD-adapted | seeds Δpre>0 | "
              "seeds Δibd<0 | verdict |", "|---|---|---|---|---|---|---|"]
        for k, s in g2["all"].items():
            L.append(f"| {k} | {fmt_ci(s)} | {s['mean_delta_pre']:+.3f} | {s['mean_delta_ibd']:+.3f} | "
                     f"{s['seeds_pre_delta_gt0']}/10 | {s['seeds_ibd_delta_lt0']}/10 | {s['verdict']} |")
        L += ["", f"Primary: AUROC epoch 1 → 10, Pretrained {p['auroc_e1_pre']:.3f} → {p['auroc_e10_pre']:.3f}, "
              f"IBD-adapted {p['auroc_e1_ibd']:.3f} → {p['auroc_e10_ibd']:.3f}; {p['n_patients']} patients "
              f"({p['n_pos_patients']} IBD). Heads on permuted labels: {g2['permuted_label_heads']}.",
              f"Cohort-specific (passes on HMP2 only): {g2['cohort_specific']}.", "",
              "![G2](../../figures/fig_g2_epochs.png)", ""]
    if g3:
        L += ["## G3 — geometry and whitening", ""]
        a = pd.DataFrame(g3["part_a"])
        cols = ["body", "mean_norm", "participation_ratio", "top_eigenvalue_frac", "dmu_best_pc", "dmu_frac_top10_pcs",
                "cos_dmu_train_hmp2"]
        L += ["Part a (AGP-IBD training features, layer-5 [CLS]):", "", "| " + " | ".join(cols) + " |",
              "|" + "---|" * len(cols)]
        for _, r in a[cols].iterrows():
            L.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
        if "D" in g3:
            L += ["", f"**Verdict: {g3['verdict']['verdict']}** (T3 variant used: {g3['t3_used']})", "",
                  "| Transform | D on HMP2 [95% CI] | in-domain AUROC e10 |", "|---|---|---|"]
            for n, v in g3["D"].items():
                L.append(f"| {n} | {fmt_ci(v['hmp2'])} | {v['indomain_e10']:.3f} |")
            pc = g3["part_c"]
            L += ["", f"Part c: max cos ≥ 0.9 at every epoch to 10: {pc['cos_ge_0.9_every_epoch_to_10']} → early "
                  f"stopping ≈ ridge: {pc['early_stopping_like_ridge']}.", "", "![G3](../../figures/fig_g3_whitening.png)"]
        else:
            L += ["", g3.get("note", "")]
    gc.out_path("gates_summary.md").write_text("\n".join(L) + "\n")


def main():
    FIG.mkdir(exist_ok=True)
    g0, g1, g2, g3 = (load(f"g{i}_summary.json") for i in range(4))
    if g1:
        fig_g1()
    if g2:
        fig_g2()
    if g3:
        fig_g3(g3)
    summary(g0, g1, g2, g3)
    print(gc.out_path("gates_summary.md").read_text())


if __name__ == "__main__":
    main()
