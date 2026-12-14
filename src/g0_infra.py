"""Gate 0: infrastructure checks (prereg/gates_v1.md). Items 1, 2 and 4 here; item 3 is src/gate_ids.py, item 5 is
src/test_gate_common.py (this script runs it and records the result).

  1  SHA-256 of every checkpoint's state_dict (+ file hash, source zip, place on the pretraining trajectory)
  2  parameter-by-parameter diff, Pretrained (pre120) vs each IBD-adapted body (ens1..ens10)
  4  cache check: 20 random samples per cohort, every cached E5 model, recomputed in float32 vs the cache

Outputs: results/gates/g0_hashes.csv, g0_trajectory.csv, g0_param_diff.csv, g0_cache.csv, g0_summary.md

    python src/g0_infra.py
"""
import hashlib
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

import pope_model as pm
from e5_states import state_path
from gate_common import RESULTS, ROOT, agp_split, load_patients, md_table

PRE = pm.path("pretrained_dir")
EPOCHS = [0, 15, 30, 45, 60, 75, 90, 105, 120]
TOL = 1e-4


def ckpt_paths():
    out = {f"pretrained epoch{e}": (PRE / f"5head5layer_epoch{e}_disc", "pretrainedmodels.zip") for e in EPOCHS}
    out.update({f"ensemble run{i}": (d, "ensemble.zip") for i, d in enumerate(pm.ensemble_dirs(), start=1)})
    return out


def load_sd(d):
    return torch.load(d / "pytorch_model.bin", map_location="cpu", weights_only=True)


def sd_hash(sd, prefix=""):
    h = hashlib.sha256()
    for k in sorted(sd):
        if not k.startswith(prefix):
            continue
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def file_hash(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def body_vector(sd):
    """Every electra.* tensor except the unused word_embeddings, flattened (for trajectory distances)."""
    return torch.cat([sd[k].flatten().float() for k in sorted(sd)
                      if k.startswith("electra.") and "word_embeddings" not in k])


def item1():
    rows, sds = [], {}
    for name, (d, src) in ckpt_paths().items():
        sd = load_sd(d)
        sds[name] = sd
        rows.append(dict(checkpoint=name, folder=str(d.relative_to(ROOT)), source=f"Dryad {src}",
                         state_dict_sha256=sd_hash(sd), body_sha256=sd_hash(sd, "electra."),
                         file_sha256=file_hash(d / "pytorch_model.bin"), n_tensors=len(sd)))
    df = pd.DataFrame(rows)
    dup = df.state_dict_sha256.duplicated(keep=False)
    df["duplicate_of"] = [", ".join(df.checkpoint[(df.state_dict_sha256 == h) & (df.checkpoint != c)])
                          for c, h in zip(df.checkpoint, df.state_dict_sha256)]
    df.to_csv(RESULTS / "g0_hashes.csv", index=False)
    # where the duplicated file sits on the pretraining trajectory
    V = {e: body_vector(sds[f"pretrained epoch{e}"]) for e in EPOCHS}
    traj = pd.DataFrame([[float((V[a] - V[b]).norm()) for b in EPOCHS] for a in EPOCHS],
                        index=[f"epoch{e}" for e in EPOCHS], columns=[f"epoch{e}" for e in EPOCHS]).round(3)
    ln = {e: float(sds[f"pretrained epoch{e}"]["electra.encoder.layer.0.output.LayerNorm.weight"].std()) for e in EPOCHS}
    traj["layer0_output_LN_weight_std"] = [round(ln[e], 4) for e in EPOCHS]
    traj.to_csv(RESULTS / "g0_trajectory.csv")
    remaining = df[df.checkpoint != "pretrained epoch0"]
    return df, traj, dict(all_unique=not dup.any(), duplicates=df.checkpoint[dup].tolist(),
                          unique_after_remedy=not remaining.state_dict_sha256.duplicated().any(), sds=sds)


def item2(sds):
    pre = sds["pretrained epoch120"]
    rows = []
    for i in range(1, 11):
        ens = sds[f"ensemble run{i}"]
        for k in sorted(ens):
            if not k.startswith("electra."):
                continue
            if k not in pre:     # electra.embeddings.position_ids: an index buffer (0..512), not a parameter
                rows.append(dict(body=f"ens{i}", parameter=k, identical=True, rel_rms_diff=0.0, block="",
                                 note="buffer absent from pre120"))
                continue
            a, b = pre[k].float(), ens[k].float()
            same = bool(torch.equal(pre[k], ens[k]))
            rel = float((a - b).pow(2).mean().sqrt() / a.pow(2).mean().sqrt().clamp_min(1e-12))
            rows.append(dict(body=f"ens{i}", parameter=k, identical=same, rel_rms_diff=rel,
                             block=k.split(".")[3] if k.startswith("electra.encoder.layer.") else ""))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "g0_param_diff.csv", index=False)
    blocks = df[df.parameter.str.startswith("electra.encoder.layer.")]
    summary = (df[~df.identical].groupby("parameter").rel_rms_diff.agg(["count", "median", "min", "max"])
               .rename(columns={"count": "bodies_differing"}).reset_index())
    return df, summary, dict(blocks_identical=bool(blocks.identical.all()), n_block_tensors=int(blocks.parameter.nunique()))


def item4():
    rng = np.random.default_rng(0)
    table = pm.input_table()
    ids = {}
    for c in ("agp_ibd", "hmp2", "hv"):
        ids[c] = pm.pope_order(pm.load_cohort(c)[0])[0]
    ids["risk"] = pm.pope_order(np.load(pm.ROOT / "data" / "processed" / "risk_512.npy"))[0]
    pick = {c: np.sort(rng.choice(len(v), 20, replace=False)) for c, v in ids.items()}
    loaders = {f"ens{i}": (lambda d=d: pm.load_classifier(d).electra) for i, d in enumerate(pm.ensemble_dirs(), start=1)}
    loaders["pre120"] = lambda: pm.load_encoder()
    loaders["pre0"] = lambda: pm.load_encoder(PRE / pm.CFG["e5"]["untrained_checkpoint"])
    rows = []
    for name, load in loaders.items():
        body = load()
        for c, idx in pick.items():
            z = np.load(state_path(name, c))
            cls, mean = pm.all_layer_features(body, ids[c][idx], table)
            for pool, fresh in (("cls", cls), ("mean", mean)):
                cached = z[pool][idx].astype(np.float32)
                diff = np.abs(fresh - cached)
                ulp = np.spacing(np.abs(z[pool][idx])).astype(np.float32)   # one float16 ulp of the cached value
                rows.append(dict(cache=f"e5_{name}_{c}", pooling=pool, dtype="float16", n=len(idx),
                                 max_abs_diff=float(diff.max()), tolerance="1e-4 + 1 fp16 ulp",
                                 max_excess=float((diff - TOL - ulp).max()), ok=bool((diff <= TOL + ulp).all())))
        if name == "pre120":   # E4b's float32 caches come from this encoder (last layer)
            for c in ("agp_ibd", "hmp2", "hv"):
                z = np.load(pm.path("features_dir") / f"e4b_{c}_sorted.npz")
                cls, mean = pm.encoder_features(body, ids[c][pick[c]], table)
                for pool, fresh in (("cls", cls), ("mean", mean)):
                    diff = np.abs(fresh - z[pool][pick[c]])
                    rows.append(dict(cache=f"e4b_{c}_sorted", pooling=pool, dtype="float32", n=20,
                                     max_abs_diff=float(diff.max()), tolerance="1e-4",
                                     max_excess=float(diff.max() - TOL), ok=bool(diff.max() <= TOL)))
        print(f"cache check {name} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "g0_cache.csv", index=False)
    return df, dict(all_ok=bool(df.ok.all()), worst=float(df.max_abs_diff.max()))


def item5():
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "test_gate_common.py"], cwd=ROOT / "src",
                       capture_output=True, text=True)
    return dict(ok=r.returncode == 0, tail=r.stdout.strip().splitlines()[-1])


def item3():
    t = pd.read_csv(RESULTS / "g0_patients.csv")
    tr, ho = agp_split()
    a = load_patients("agp_ibd")
    leak = len(set(a.patient_id[tr]) & set(a.patient_id[ho]))
    per = t[t.cohort.isin(["agp_ibd", "hmp2", "hv", "risk"])]
    ok = per.labels_constant_within_patient.astype(str).eq("True").all() and leak == 0 and len(per) == 4
    return t, dict(ok=bool(ok), leak=leak)


def main():
    h, traj, r1 = item1()
    print(h[["checkpoint", "state_dict_sha256", "duplicate_of"]].to_string(index=False), flush=True)
    d, dsum, r2 = item2(r1.pop("sds"))
    print(dsum.to_string(index=False), flush=True)
    t3, r3 = item3()
    c, r4 = item4()
    r5 = item5()
    fmt = lambda b: "PASS" if b else "FAIL"
    item1_verdict = ("PASS" if r1["all_unique"] else
                     "FAIL as specified; PASS after the pre-specified remedy" if r1["unique_after_remedy"] else "FAIL")
    overall = r1["unique_after_remedy"] and r2["blocks_identical"] and r3["ok"] and r4["all_ok"] and r5["ok"]
    L = ["# Gate 0: infrastructure\n", "Pre-registration: `prereg/gates_v1.md`. Scripts: `src/g0_infra.py`, "
         "`src/gate_ids.py`, `src/test_gate_common.py`.\n",
         "| Item | Check | Result |", "|---|---|---|",
         f"| 1 | 19 state_dict SHA-256 all different | {item1_verdict}: duplicates {', '.join(r1['duplicates']) or 'none'} |",
         f"| 2 | encoder.layer.0–4 identical, pre120 vs ens1..ens10 | {fmt(r2['blocks_identical'])} "
         f"({r2['n_block_tensors']} block tensors × 10 bodies) |",
         f"| 3 | patient tables, labels constant, no AGP split leak | {fmt(r3['ok'])} (patients on both sides: {r3['leak']}) |",
         f"| 4 | cache = model (20 samples × 4 cohorts × 12 models + E4b) | {fmt(r4['all_ok'])} "
         f"(largest raw |diff| {r4['worst']:.2e}) |",
         f"| 5 | evaluate() unit tests | {fmt(r5['ok'])} ({r5['tail']}) |",
         f"\n**Gate 0: {'PASS (after the pre-specified remedy for item 1)' if overall and not r1['all_unique'] else fmt(overall)}.**\n",
         "## 1. Checkpoint hashes\n", "| Checkpoint | Source | state_dict SHA-256 | Duplicate of |", "|---|---|---|---|"]
    for r in h.itertuples():
        L.append(f"| {r.checkpoint} | {r.source} | `{r.state_dict_sha256[:16]}…` | {r.duplicate_of or '—'} |")
    L += ["\nWhere the duplicated file sits (L2 distance between bodies, word embeddings excluded):\n",
          "| | " + " | ".join(traj.columns[:-1]) + " | LN std |", "|---" * (len(traj.columns) + 1) + "|"]
    for idx, r in traj.iterrows():
        L.append(f"| {idx} | " + " | ".join(f"{v:.2f}" for v in r.iloc[:-1]) + f" | {r.iloc[-1]:.4f} |")
    L += ["\nThe shared file is 2.27 from epoch 90 and 2.08 from epoch 120 but 12.5 from epoch 15, and its LayerNorm "
          "spread falls between epochs 90 and 120: it is the genuine epoch-105 checkpoint. `epoch0` is a mislabelled "
          "copy; no untrained checkpoint was distributed. Remedy (pre-specified): `pre0` is retired as a control; "
          "G1's C2 is the genuine random initialisation.\n",
          "## 2. Which parameters fine-tuning changed (pre120 vs IBD-adapted bodies)\n",
          "| Parameter | Bodies differing | Relative RMS diff, median [min, max] |", "|---|---|---|"]
    for r in dsum.itertuples():
        L.append(f"| `{r.parameter}` | {r.bodies_differing}/10 | {r.median:.3f} [{r.min:.3f}, {r.max:.3f}] |")
    L += ["\nEvery other `electra.*` tensor, including all of `encoder.layer.0`–`4`, is bit-identical in all 10 bodies."
          if r2["blocks_identical"] else "\n**Some block tensors differ: see g0_param_diff.csv.**",
          "\n## 3. Patient tables\n", md_table(t3),
          "\n## 4. Cache vs model\n",
          "Worst row per cache file (float16 caches: tolerance 1e-4 + one float16 ulp of the cached value).\n",
          md_table(c.sort_values("max_abs_diff").groupby("cache").tail(1).sort_values("cache")
                   [["cache", "dtype", "max_abs_diff", "ok"]], "{:.2e}")]
    (RESULTS / "g0_summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:12]))


if __name__ == "__main__":
    main()
