"""Week 3 (EXPLORATORY): how precise would the estimates be on a cohort of Zhou's size (50 CD + 45 HC)?

Zhou et al. 2018 gives one stool sample per person, 50 CD and 45 healthy after the draft prereg's curation (before
sequencing QC). Before prereg-v2 is locked, this asks what a study of that size can resolve, using cohorts whose
results are already open. Each cohort stands in for the population: a simulated study draws 50 IBD and 45 control
patients from it, with replacement, within each class; the trained heads stay fixed (their patient-mean scores are
reused), so the spread is the sampling error of a 95-person external cohort.

Estimands (each computed exactly as on the full set, perhead, paired seeds):
    D                  D on raw features with Pope's head (w1 T0/pope/paired), the replication target
    lr10x - lr1        D(pope_lr10x) - D(pope), week 1's learning-speed contrast (if w1's lr cells exist)
    M(cov)             D(raw) - D(scores residualised on log n_taxa and log depth within the set), w3_shortcut.py
    M(<cell>)          D(raw) - D(cell) for week 3's direction interventions (if w3_direction.py has run)
Per cohort and estimand: the full-cohort value and its CI, the mean and SD over simulated studies, the expected
half-width of a 95% CI (1.96 SD), and two power figures for a one-sided claim in the full-cohort direction:
    power_approx   share of studies whose estimate lies more than 1.96 SD from 0 in that direction (all studies)
    power_nested   share of studies whose own percentile CI (class-stratified bootstrap within the study, n_inner
                   draws, as the draft Zhou prereg specifies) excludes 0 in that direction (first n_nested studies;
                   D, the lr contrast and M of cov, pre_up, ens_down and swap only)
Caveats in the summary: the stand-in cohorts are biopsies or stool, CD and UC mixed; Zhou is adult stool, CD only,
on another continent and through another pipeline. The SD is the part that transfers, the means do not.

    python src/w3_precision.py              # -> results/mech/w3p_precision.csv, w3p_summary.md
"""
import argparse

import numpy as np
import pandas as pd

import gates_common as gc
import w1_mechanism as w1
import w3_direction as w3
import w3_shortcut as ws
from gate_eval import patient_resamples, patient_table

N_POS, N_NEG = 50, 45
SEED = 2026
NESTED = ["D", "lr10x - lr1", "M(cov)", "M(pre_up)", "M(ens_down)", "M(swap)"]      # the nested bootstrap is the slow part


def sources():
    """{estimand: (z_a, z_b or None)}: the estimand is D(z_a) - D(z_b), or D(z_a) alone."""
    def load(path):
        z = np.load(path)
        return {k: z[k] for k in z.files}
    out = {}
    raw_path = w3.score_file("raw")
    base = load(raw_path if raw_path.exists() else w1.score_file("T0", "pope", "paired"))
    out["D"] = (base, None)
    lr = w1.score_file("T0", "pope_lr10x", "paired")
    if lr.exists():
        out["lr10x - lr1"] = (load(lr), base)
    res = dict(base)
    for set_name in w1.TEST_SETS:
        res[set_name] = ws.residualise(base[set_name], ws.covariates(set_name)).astype(np.float32)
    out["M(cov)"] = (base, res)
    if raw_path.exists():
        for c in w3.CELLS:
            if c != "raw" and w3.score_file(c).exists():
                out[f"M({c})"] = (base, w3.merged(c, base))
    return out


def d_rows(z, set_name, draws):
    """D per draw (n_draws,) and on the full set."""
    A, E, Ab, Eb, _ = w1.set_aurocs(z, set_name, draws)
    dp, di = w1.estimands(A, E)["perhead"]
    bp, bi = w1.estimands(Ab, Eb)["perhead"]
    return bp.mean(-1) - bi.mean(-1), float(dp.mean() - di.mean())


def estimate_all(srcs, set_name, draws):
    """{estimand: (per-draw values, full-set value)}, each distinct score set scored once."""
    memo = {}

    def d(z):
        if id(z) not in memo:
            memo[id(z)] = d_rows(z, set_name, draws)
        return memo[id(z)]
    res = {}
    for name, (a, b) in srcs.items():
        da, fa = d(a)
        if b is None:
            res[name] = (da, fa)
        else:
            db, fb = d(b)
            res[name] = (da - db, fa - fb)
    return res


def studies(plab, n, rng):
    pos, neg = np.flatnonzero(plab == 1), np.flatnonzero(plab == 0)
    return np.stack([np.r_[rng.choice(pos, N_POS), rng.choice(neg, N_NEG)] for _ in range(n)])


def inner(study, n_inner, rng):
    """Class-stratified resamples of one study's patients (indices into the full cohort)."""
    p, q = study[:N_POS], study[N_POS:]
    return np.stack([np.r_[rng.choice(p, N_POS), rng.choice(q, N_NEG)] for _ in range(n_inner)])


def run(n_studies, n_nested, n_inner, n_boot, only=None):
    srcs = sources()
    if only:
        srcs = {k: v for k, v in srcs.items() if k in only}
    rows = []
    for set_name in w1.TEST_SETS:
        y, g = gc.set_labels_groups(set_name)
        _, plab = patient_table(y, g)
        rng = np.random.default_rng(SEED)
        S = studies(plab, n_studies, rng)
        full_draws = patient_resamples(plab, n_boot, gc.G["boot_seed"])
        sim, boot = estimate_all(srcs, set_name, S), estimate_all(srcs, set_name, full_draws)
        nested_srcs = {k: v for k, v in srcs.items() if k in NESTED}
        nested = {k: [] for k in nested_srcs}
        for k in range(min(n_nested, n_studies)):
            res = estimate_all(nested_srcs, set_name, inner(S[k], n_inner, np.random.default_rng(SEED + 1 + k)))
            for name, (e, _) in res.items():
                lo, hi = np.percentile(e, [2.5, 97.5])
                nested[name].append(lo > 0 if sim[name][1] >= 0 else hi < 0)
        for name in srcs:
            est, full = sim[name]
            fb = boot[name][0]
            sign = 1.0 if full >= 0 else -1.0
            sd = float(est.std(ddof=1))
            nest = nested.get(name, [])
            rows.append({"set": set_name, "estimand": name, "n_pos_cohort": int(plab.sum()),
                         "n_neg_cohort": int((plab == 0).sum()), "full": full,
                         "full_ci_lo": float(np.percentile(fb, 2.5)), "full_ci_hi": float(np.percentile(fb, 97.5)),
                         "sim_mean": float(est.mean()), "sim_sd": sd, "half_width": 1.96 * sd,
                         "power_approx": float(np.mean(sign * est > 1.96 * sd)),
                         "power_nested": float(np.mean(nest)) if nest else np.nan, "n_nested": len(nest)})
            print(f"{set_name:12s} {name:18s} full {full:+.3f}  SD at 50/45 {sd:.3f}  "
                  f"power ~ {rows[-1]['power_approx']:.2f}", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(w1.out(f"w3p_precision{'_sub' if only else ''}.csv"), index=False)
    return d


def summary(d, n_studies, n_nested, n_inner, suffix=""):
    L = ["# Week 3 (EXPLORATORY): precision at Zhou's size (50 CD + 45 HC)", "",
         f"{n_studies:,} simulated studies per cohort (class-stratified, with replacement, heads fixed); nested "
         f"bootstrap ({n_inner:,} draws) on the first {n_nested}. Half-width = 1.96 x SD across studies. Power is for "
         "a 95% CI wholly on the full-cohort side of 0.", "",
         "| set | estimand | full cohort [95% CI] (IBD/control patients) | SD at 50/45 | expected CI half-width | "
         "power (normal) | power (nested) |", "|---|---|---|---|---|---|---|"]
    for r in d.itertuples():
        L.append(f"| {r.set} | {r.estimand} | {r.full:+.3f} [{r.full_ci_lo:+.3f}, {r.full_ci_hi:+.3f}] "
                 f"({r.n_pos_cohort}/{r.n_neg_cohort}) | {r.sim_sd:.3f} | ±{r.half_width:.3f} | {r.power_approx:.2f} | "
                 f"{'' if np.isnan(r.power_nested) else f'{r.power_nested:.2f}'} |")
    L += ["", "Caveat: the stand-in cohorts are not Zhou (tissue, CD + UC, country, pipeline). Read the SD and "
          "half-width; the means and power hold only if Zhou's true effect equals the stand-in's."]
    w1.out(f"w3p_summary{suffix}.md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--studies", type=int, default=2000)
    ap.add_argument("--nested", type=int, default=100)
    ap.add_argument("--inner", type=int, default=500)
    ap.add_argument("--n-boot", type=int, default=gc.G["n_boot"])
    ap.add_argument("--estimands", nargs="+", help="only these (e.g. D 'M(cov)'); output files get a _sub suffix")
    a = ap.parse_args()
    d = run(a.studies, a.nested, a.inner, a.n_boot, a.estimands)
    suffix = "_sub" if a.estimands else ""
    summary(d, a.studies, a.nested, a.inner, suffix)
    print(w1.out(f"w3p_summary{suffix}.md").read_text())


if __name__ == "__main__":
    main()
