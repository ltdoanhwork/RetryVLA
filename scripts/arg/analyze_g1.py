#!/usr/bin/env python
"""ARG G1 analysis (rules: NOTES 2026-12-07 07:55 UTC). python -m scripts.arg.analyze_g1 -> runs/_analysis/arg/g1.md"""

from __future__ import annotations

import glob
import json
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from retryvla import REPO_ROOT
from retryvla.search.cem import roughness

OUT = REPO_ROOT / "runs/_analysis/arg"
ARMS = ("C0", "C1", "M1", "M2", "A1", "A2")
LABEL = {"C0": "C0 wm_diverse (verif_m5b)", "C1": "C1 random (verif_m5b)", "M1": "M1 ARG-obs",
         "M2": "M2 ARG-priv (min veto)", "A1": "A1 graph prior, no WM", "A2": "A2 ARG routes ranked by imagined C^pi"}


def mcnemar(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return n01, n10, p


def signflip(d: np.ndarray, reps: int = 10000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    s = rng.choice([-1, 1], (reps, len(d)))
    return float((np.abs((s * d).mean(1)) >= obs - 1e-12).mean())


def boot(d: np.ndarray, reps: int = 10000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(reps)])
    return float(np.quantile(m, .025)), float(np.quantile(m, .975))


def flips(a):
    g = np.sign(a[..., 6])
    return (np.diff(g, axis=-1) != 0).sum(-1)


def main() -> None:
    files = sorted(glob.glob(str(REPO_ROOT / "data/arg/g1/*.pt")))
    rows, cov = [], {}
    for f in files:
        d = torch.load(f, weights_only=False)
        rows += d["rows"]
        iid = Path(f).stem
        r = pd.DataFrame(d["rows"])
        cov[iid] = {"arg_union_solved": bool(r.drop_duplicates("uid").success.any()),
                    "arg_union_n": int(r.uid.nunique()), "n_verified": d["n_verified"]}
    df = pd.DataFrame(rows)
    iids = sorted(df.instance_id.unique())
    # controls from verif_m5b (0 new sim)
    ctl = []
    for iid in iids:
        v = torch.load(REPO_ROOT / f"data/wm/verif_m5b/{iid}.pt", weights_only=False)
        s, y, A = np.array(v["source"]), v["success"].bool().numpy(), v["actions"].float().numpy()
        R, F = roughness(A), flips(A)
        cov[iid]["m5b64_solved"] = bool(y.any())
        for arm, src in (("C0", "wm_diverse"), ("C1", "random")):
            for j, k in enumerate(np.nonzero(s == src)[0]):
                ctl.append({"instance_id": iid, "arm": arm, "slot": j, "success": bool(y[k]), "rough": float(R[k]),
                            "flips": int(F[k]), "score": float(v["pred_value"][k]) if src != "random" else np.nan,
                            "kind": src})
    df = pd.concat([df, pd.DataFrame(ctl)], ignore_index=True)
    df.to_parquet(OUT / "g1_rows.parquet")
    hits = df.groupby(["arm", "instance_id"]).success.sum().unstack(0).reindex(iids)
    solved = hits > 0
    L = [f"# ARG G1 (online): {len(iids)} held-out instances, 16 verified / arm\n",
         "| arm | solved | hits / inst | SR / verif | succ roughness | succ gripper flips | mean own score | own gap (score - SR) | "
         "score imag - score TRUE end | FP (score > 0.5) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    summ = {}
    for arm in ARMS:
        g = df[df.arm == arm]
        if g.empty:
            continue
        sr = g.success.mean()
        su = g[g.success]
        sc = g.score.mean() if g.score.notna().any() else np.nan
        if arm in ("M1", "M2", "A1"):
            col = {"M1": "arg_obs", "M2": "arg_min", "A1": "arg_min"}[arm]
            tg = (g[col] - g.arg_true).mean()
        elif arm == "A2":
            tg = (g.c_wm - g.c_true).mean()
        else:
            tg = np.nan
        pos = g[g.score > 0.5]
        fp = 1 - pos.success.mean() if len(pos) else np.nan
        summ[arm] = {"solved": float(solved[arm].mean()), "hits": float(hits[arm].mean()), "sr": float(sr),
                     "gap": float(sc - sr) if sc == sc else None, "true_gap": float(tg) if tg == tg else None,
                     "fp": float(fp) if fp == fp else None}
        L.append(f"| {LABEL[arm]} | {solved[arm].mean():.3f} | {hits[arm].mean():.2f} | {sr:.3f} | "
                 f"{su.rough.mean():.4f} | {su.flips.mean():.2f} | {sc:.3f} | {sc - sr:+.3f} | {tg:+.3f} | "
                 f"{fp:.3f} (n {len(pos)}) |")
    L += ["\nScores: C0 = WM v1 + C^pi v2 imagined (pred_value), M1 = arg_obs, M2 = arg_min, A1 = graph prior "
          "(not a probability), A2 = imagined C^pi. 'score TRUE end' = the same score on the TRUE t = 50 state "
          "(arg_true / C^pi on the true latent).\n",
          "## Paired tests (unit = instance)\n",
          "| comparison | solved a / b | n01 / n10 | McNemar p | d hits / inst [95% CI] | sign-flip p |",
          "|---|---|---|---|---|---|"]
    tests = {}
    for a_, b_ in (("M1", "C0"), ("M2", "C0"), ("A1", "C0"), ("A2", "C0"), ("M2", "A1"), ("M2", "A2"), ("M1", "A1"),
                   ("M1", "M2"), ("C0", "C1")):
        if a_ not in hits or b_ not in hits:
            continue
        n01, n10, p = mcnemar(solved[a_].values, solved[b_].values)
        d = (hits[a_] - hits[b_]).values.astype(float)
        lo, hi = boot(d)
        sp = signflip(d)
        tests[f"{a_}_vs_{b_}"] = {"n01": n01, "n10": n10, "p_mcnemar": p, "d_hits": float(d.mean()), "ci": [lo, hi],
                                  "p_signflip": sp}
        L.append(f"| {a_} vs {b_} | {solved[a_].mean():.3f} / {solved[b_].mean():.3f} | {n01} / {n10} | {p:.3f} | "
                 f"{d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] | {sp:.4f} |")
    # coverage
    cv = pd.DataFrame(cov).T
    new = int((cv.arg_union_solved & ~cv.m5b64_solved).sum())
    lost = int((~cv.arg_union_solved & cv.m5b64_solved).sum())
    L += [f"\n## Coverage\n",
          f"ARG union (<= 64 distinct verified routes / instance, mean {cv.arg_union_n.mean():.1f}) solves "
          f"{int(cv.arg_union_solved.sum())} / {len(cv)}; the 64 verif_m5b candidates solve {int(cv.m5b64_solved.sum())}. "
          f"Solved by ARG and by none of the 64: **{new}**; solved by the 64 and by no ARG route: {lost}."]
    # by route kind
    L += ["\n## ARG arms by route kind (share of picks / SR)\n", "| arm | edge | reach | reach_fast |", "|---|---|---|---|"]
    for arm in ("M1", "M2", "A1", "A2"):
        g = df[df.arm == arm]
        if g.empty:
            continue
        cells = []
        for k in ("edge", "reach", "reach_fast"):
            m = g.kind == k
            cells.append(f"{m.mean():.2f} / {g.success[m].mean():.3f}" if m.any() else "- / -")
        L.append(f"| {arm} | " + " | ".join(cells) + " |")
    # calibration of the ARG score on its OWN picks
    L += ["\n## Calibration on own picks (M1 arg_obs, M2 arg_min): mean score vs SR per bin\n",
          "| arm | bin | n | mean score | SR |", "|---|---|---|---|---|"]
    for arm, col in (("M1", "arg_obs"), ("M2", "arg_min"), ("A2", "c_wm")):
        g = df[df.arm == arm]
        if g.empty:
            continue
        b = pd.cut(g[col], [0, .1, .2, .3, .5, 1.0], include_lowest=True)
        for iv, gg in g.groupby(b, observed=True):
            L.append(f"| {arm} | {iv} | {len(gg)} | {gg[col].mean():.3f} | {gg.success.mean():.3f} |")
    # rules
    def rule_promising(arm):
        t = tests.get(f"{arm}_vs_C0")
        if t is None:
            return False
        return t["d_hits"] > 0 and t["p_signflip"] < 0.10 and t["n01"] >= t["n10"] and abs(summ[arm]["gap"]) <= 0.15
    dec = {"promising_M1": rule_promising("M1"), "promising_M2": rule_promising("M2"),
           "wm_adds_value": bool(tests.get("M2_vs_A1", {}).get("d_hits", 0) > 0 and tests.get("M2_vs_A1", {}).get("p_signflip", 1) < 0.10),
           "R1_matters": bool(tests.get("M2_vs_A2", {}).get("d_hits", 0) > 0 and tests.get("M2_vs_A2", {}).get("p_signflip", 1) < 0.10),
           "coverage": new >= 4, "new_solved": new}
    L += ["\n## Pre-registered rules\n"] + [f"- {k}: **{v}**" for k, v in dec.items()]
    (OUT / "g1.md").write_text("\n".join(L) + "\n")
    (OUT / "g1.json").write_text(json.dumps({"summary": summ, "tests": tests, "decision": dec, "n": len(iids)}, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
