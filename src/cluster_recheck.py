"""Re-check every cross-study CI that can be rebuilt from the saved predictions, with a subject-clustered bootstrap.

For each comparison the script writes the published sample-level CI (recomputed here, and checked against the
summaries) next to the subject-level CI, and flags every claim whose verdict changes.

    python src/cluster_recheck.py                # needs data/subjects/{hmp2,hv}_subjects.csv (src/link_subjects.py)
    python src/cluster_recheck.py --cohorts hv   # only the cohorts listed (e.g. while HMP2 has no subject table)
    python src/cluster_recheck.py --sample-only  # sample-level only: reproduces the published CIs, no subject IDs needed
    python src/cluster_recheck.py --inferred calibrated   # clusters from src/infer_clusters.py (sensitivity only)

Halfvarson's table can come from src/link_subjects_qiita.py (Qiita study 1629) when Tataru's files are unavailable.

Outputs: results/cluster_ci.csv, results/cluster_ci_summary.md.

Null value: 0 for ΔAUROC, 0.5 for a single AUROC. A verdict is "excludes" when the 95% CI lies strictly on one side.

Covered here (everything with saved per-sample predictions):
  repro   Pope's released ensemble, AUROC (E4 `sorted`)
  phase0  RF encodings, ΔAUROC vs `ra` on seed-averaged predictions, balanced and unweighted RF
  e4      test-time order / dropout / top-K / random-K, ΔAUROC vs Pope's order; random-K vs top-K
  e4b     fresh linear heads on frozen features, AUROC per seed
  e5b     Pope's head recipe: ΔAUROC vs epoch 1; ablations vs `pope` at the same epoch; ensemble AUROC at 1 and 50
Not covered (need the raw cohort arrays or cached features, so they run where data/raw exists): E5c (richness and
depth models), E10 (label-shuffle null: should permute labels by subject), E5b logistic-regression sweep. E8 uses a
different cohort with one sample per person.
"""
import argparse
import re
from datetime import datetime

import numpy as np
import pandas as pd

import cluster_boot as cb
from _paths import RESULTS

PREDS = RESULTS / "preds"
COHORTS = {"hmp2": "HMP2", "hv": "Halfvarson"}
N_BOOT, SEED = 1000, 0


def verdict(lo, hi, null):
    return "above" if lo > null else "below" if hi < null else "includes"


def e4_probs(cond, cohort):
    """[(y, ensemble P(IBD))] over the condition's repeats, in repeat order."""
    files = sorted(PREDS.glob(f"e4_{cond}_r*_{cohort}.npz"), key=lambda f: int(re.search(r"_r(\d+)_", f.name).group(1)))
    return [(z["y"], z["probs"].mean(0)) for z in map(np.load, files)]


def seed_avg(pattern):
    files = sorted(PREDS.glob(pattern))
    if not files:
        return None
    zs = [np.load(f) for f in files]
    return zs[0]["y"], np.mean([z["p"] for z in zs], axis=0)


def comparisons():
    """Yield (section, label, cohort, kind, y, a, b): kind 'auroc' (b None) or 'delta' (a may be a list of repeats)."""
    for c in COHORTS:
        y, p = e4_probs("sorted", c)[0]
        yield "repro", "Pope's ensemble (sorted)", c, "auroc", y, p, None
    for rf, tag in [("balanced", "canonical"), ("unweighted", "canonical_unweighted")]:
        for c in COHORTS:
            ref = seed_avg(f"ra_{tag}_cross_{c}_seed*.npz")
            for e in ["pa", "rank_within", "clr", "rank_raw"]:
                s = seed_avg(f"{e}_{tag}_cross_{c}_seed*.npz")
                if s is not None and ref is not None:
                    yield "phase0", f"{e} − ra (RF {rf})", c, "delta", ref[0], s[1], ref[1]
    conds = ["ties", "shuffle", "reverse", "pope_dropout"] + [f"top{k}" for k in (16, 32, 64, 128, 256)] + \
            [f"rand{k}" for k in (16, 32, 64, 128, 256)]
    for c in COHORTS:
        y, base = e4_probs("sorted", c)[0]
        for cond in conds:
            reps = e4_probs(cond, c)
            if reps:
                yield "e4", f"{cond} − sorted", c, "delta", y, [p for _, p in reps], base
            if cond.startswith("rand") and e4_probs("top" + cond[4:], c):
                yield "e4", f"{cond} − top{cond[4:]}", c, "delta", y, [p for _, p in reps], e4_probs("top" + cond[4:], c)[0][1]
    for f in sorted(PREDS.glob("e4b_*_s*_*.npz")):
        m = re.match(r"e4b_(.+)_s(\d+)_(hmp2|hv)\.npz", f.name)
        z = np.load(f)
        yield "e4b", f"{m.group(1)} seed {m.group(2)}", m.group(3), "auroc", z["y"], z["p"], None
    pope = np.load(PREDS / "e5b_pope_80.npz")
    ep = pope["epochs"].tolist()
    for c in COHORTS:
        y, P = pope[f"{c}_y"], pope[f"{c}_p"].mean(0)
        for e in (1, 50):
            yield "e5b", f"pope ensemble, epoch {e}", c, "auroc", y, P[ep.index(e)], None
        for e in (5, 10, 20, 50):
            yield "e5b", f"pope epoch {e} − epoch 1", c, "delta", y, P[ep.index(e)], P[ep.index(1)]
    for f in sorted(PREDS.glob("e5b_*_80.npz")):
        name = f.name[4:-7]
        if name == "pope" or name.startswith("e7_"):
            continue
        z = np.load(f)
        for c in COHORTS:
            y, P = z[f"{c}_y"], z[f"{c}_p"].mean(0)
            for e in (1, 50):
                yield "e5b", f"{name} − pope, epoch {e}", c, "delta", y, P[z["epochs"].tolist().index(e)], \
                    pope[f"{c}_p"].mean(0)[ep.index(e)]


def run(sample_only, cohorts=None, inferred=None):
    cohorts = list(cohorts or COHORTS)
    path = lambda c: cb.SUBJECTS / "inferred" / f"{c}_subjects_{inferred}.csv" if inferred else None
    groups = {} if sample_only else {c: cb.load_groups(c, path=path(c)) for c in cohorts}
    rows = []
    for sec, label, c, kind, y, a, b in comparisons():
        if c not in cohorts:
            continue
        f = (lambda g: cb.auroc_ci(y, a, g, N_BOOT, SEED)) if kind == "auroc" else \
            (lambda g: cb.delta_auroc_ci(y, a, b, g, N_BOOT, SEED))
        null = 0.5 if kind == "auroc" else 0.0
        est, slo, shi = f(None)
        r = dict(section=sec, comparison=label, cohort=COHORTS[c], kind=kind, estimate=est,
                 sample_lo=slo, sample_hi=shi, sample_verdict=verdict(slo, shi, null))
        if not sample_only:
            g = groups[c]
            assert len(g) == len(y)
            _, clo, chi = f(g)
            r.update(cluster_lo=clo, cluster_hi=chi, cluster_verdict=verdict(clo, chi, null),
                     width_ratio=(chi - clo) / (shi - slo) if shi > slo else np.nan)
            r["changed"] = r["cluster_verdict"] != r["sample_verdict"]
        rows.append(r)
        print(f"{sec:7s} {COHORTS[c]:10s} {label:40s} {est:+.3f} [{slo:+.3f}, {shi:+.3f}]"
              + ("" if sample_only else f" -> [{clo:+.3f}, {chi:+.3f}] {'CHANGED' if r['changed'] else ''}"), flush=True)
    df = pd.DataFrame(rows)
    tag = "_sample_only" if sample_only else f"_inferred_{inferred}" if inferred else ""
    df.round(4).to_csv(RESULTS / f"cluster_ci{tag}.csv", index=False)
    if not sample_only:
        write_summary(df, groups, tag, inferred, [c for c in COHORTS if c not in cohorts])
    return df


def write_summary(df, groups, tag="", inferred=None, skipped=()):
    fmt = lambda e, lo, hi: f"{e:+.3f} [{lo:+.3f}, {hi:+.3f}]"
    L = ["# Subject-clustered bootstrap: re-check of cross-study CIs\n",
         f"_Generated {datetime.now():%Y-%m-%d %H:%M} by `src/cluster_recheck.py`._\n",
         f"{N_BOOT} resamples of subjects with replacement (all of a drawn subject's samples kept), seed {SEED}, "
         "percentile 95% CI; draws with one class are skipped. Sample-level column = the method used so far.\n",
         *([f"**Sensitivity analysis: clusters are INFERRED from taxa similarity (level `{inferred}`, "
            "src/infer_clusters.py), not patient IDs.**\n"] if inferred else []),
         "| Cohort | Samples | Subjects | Mean samples/subject | Max |", "|---|---|---|---|---|"]
    for c, g in groups.items():
        d = cb.design_effect(g)
        L.append(f"| {COHORTS[c]} | {d['n']} | {d['subjects']} | {d['mean_per_subject']:.2f} | {d['max_per_subject']} |")
    for c in skipped:
        L.append(f"| {COHORTS[c]} | not re-checked: no subject table (data/subjects/{c}_subjects.csv) | | | |")
    ch = df[df.changed]
    L += [f"\n**{len(ch)} of {len(df)} verdicts change**; {int((df.sample_verdict != 'includes').sum())} sample-level "
          f"CIs excluded the null, {int((df.cluster_verdict != 'includes').sum())} still do. Median CI width ratio "
          f"(subject / sample): {df.width_ratio.median():.2f}.\n"]
    for title, sub in [("Verdicts that change", ch), ("All comparisons", df)]:
        L += [f"\n## {title}\n", "| Section | Comparison | Cohort | Estimate, sample CI | Subject CI | Verdict |",
              "|---|---|---|---|---|---|"]
        for r in sub.itertuples():
            L.append(f"| {r.section} | {r.comparison} | {r.cohort} | {fmt(r.estimate, r.sample_lo, r.sample_hi)} | "
                     f"[{r.cluster_lo:+.3f}, {r.cluster_hi:+.3f}] | {r.sample_verdict} → {r.cluster_verdict} |")
    (RESULTS / f"cluster_ci{tag}_summary.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-only", action="store_true")
    ap.add_argument("--cohorts", nargs="+", choices=list(COHORTS), help="re-check only these cohorts (default: all)")
    ap.add_argument("--inferred", help="level from src/infer_clusters.py, e.g. calibrated")
    a = ap.parse_args()
    run(a.sample_only, a.cohorts, a.inferred)
