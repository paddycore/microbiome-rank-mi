"""Combine the gate summaries into results/gates/summary.md and place the outcome in the plan's decision table.

    python src/gates_report.py
"""
from datetime import datetime

import pandas as pd

from gate_common import RESULTS

DECISION = {  # (G2, G3) -> (paper axis, next work, venue), from the plan's combined decision table
    ("full pass", "1 Scale"): ("Audit: feature norm acts as an effective learning rate",
                               "component swap (GPT A1): which part changes the norm", "workshop"),
    ("full pass", "2 Spectral"): ("Audit + mechanism: fine-tuning changes the spectrum, early stopping acts as a "
                                  "spectral regulariser", "Gemini module B as the axis + GPT A1", "TMLR"),
    ("full pass", "3 Still a puzzle"): ("Mechanism (GPT Idea A): high risk, highest payoff",
                                        "A1 → subspace analysis (Idea B) → activation patching", "TMLR or MI workshop"),
    ("fail", None): ("Gemini-style audit: fragility of the stopping point + E10/E11 + G1's random baseline",
                     "Gemini modules B + C", "workshop, or PLOS CB if a bio journal is wanted"),
}


def decide(g2, g3):
    if g2 == "full pass":
        return DECISION.get((g2, g3), ("as the G3 row", "as the G3 row", "as the G3 row"))
    if g2 == "partial":
        row = DECISION.get(("full pass", g3), ("as the G3 row",) * 3)
        return (row[0] + ' (question becomes the "rate of decay")', row[1], row[2])
    if g2.startswith("inconclusive"):
        return ("not evidence of no effect: needs another cohort or goes in as a limitation",
                "more cohorts / report as limitation", "—")
    return DECISION[("fail", None)]


def main():
    R = pd.read_csv(RESULTS / "g2_D.csv")
    g2 = R[(R.set == "HMP2") & (R.ids == "primary")].verdict.iloc[0]
    g3_text = (RESULTS / "g3_summary.md").read_text() if (RESULTS / "g3_summary.md").exists() else ""
    g3 = None
    for v in ("1 Scale", "2 Spectral", "3 Still a puzzle", "Borderline"):
        if f"**Verdict: {v}" in g3_text:
            g3 = v
    V = pd.read_csv(RESULTS / "g1_verdicts.csv")
    prim = V[V.target.isin(["log_ntaxa", "log_depth"])].verdict
    g1 = prim.iloc[0] if prim.nunique() == 1 else "mixed: " + " / ".join(prim)
    axis, nxt, venue = decide(g2, g3)
    sec = {s: R[(R.set == s) & (R.ids == "primary")] for s in ("RISK ileum", "Halfvarson")}
    sec_txt = "; ".join(f"{s}: {r.verdict.iloc[0]}, D = {r.D.iloc[0]:+.3f} [{r.ci_lo.iloc[0]:+.3f}, "
                        f"{r.ci_hi.iloc[0]:+.3f}]" for s, r in sec.items() if len(r))
    expl = ""
    for line in g3_text.splitlines():
        if line.startswith("Verdict by the G3 rule:"):
            expl = line.replace("Verdict by the G3 rule:", "").strip().rstrip(".")
    L = ["# Gate checks G0–G3: summary\n", f"_Generated {datetime.now():%Y-%m-%d %H:%M} by `src/gates_report.py`. "
         "Pre-registration: `prereg/gates_v1.md` (thresholds from the 14 Dec plan, not yet agreed with the advisor: "
         "exploratory dry run)._\n",
         "| Gate | Verdict | Details |", "|---|---|---|",
         "| G0 | PASS after the pre-specified remedy | [g0_summary.md](g0_summary.md) |",
         f"| G1 | {g1} | [g1_summary.md](g1_summary.md) |",
         f"| G2 | {g2} (HMP2, primary) | [g2_summary.md](g2_summary.md) |",
         f"| G3 | {g3 or 'part a only (pre-registered scope)'} | [g3_summary.md](g3_summary.md) |",
         f"\nG2 secondary sets: {sec_txt}.",
         (f"\nEXPLORATORY (outside prereg v1), G3 parts b/c run because RISK ileum passed G2: {expl}." if expl else ""),
         "\n## Where this lands in the plan's decision table\n",
         f"- Paper axis: **{axis}**", f"- Next work: {nxt}", f"- Venue: {venue}",
         "- G1 goes into every row: result A → probing control; result B → correct the pre0 claim openly."]
    (RESULTS / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
