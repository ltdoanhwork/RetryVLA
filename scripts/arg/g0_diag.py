#!/usr/bin/env python
"""ARG G0 diagnosis (after the G0 FAIL; NOTES 2026-12-07): paired instance bootstrap of p@1 / p@4 vs c_wm,
reachability of the 1 - p@4 <= 0.60 threshold (pool oracle), and per-source breakdown. 0 new sim.

python -m scripts.arg.g0_diag
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from retryvla import REPO_ROOT

OUT = REPO_ROOT / "runs/_analysis/arg"


def per_inst(df, col, k):
    r = {}
    for iid, g in df.groupby("instance_id"):
        t = g.sort_values(col, ascending=False)
        r[iid] = t.success.head(k).mean()
    return pd.Series(r)


def main() -> None:
    df = pd.read_parquet(OUT / "g0_rows.parquet")
    rng = np.random.default_rng(0)
    L = ["# ARG G0 diagnosis (0 new sim)\n"]
    # pool oracle: best possible p@4 = min(1, n_success / 4)
    ns = df.groupby("instance_id").success.sum()
    orc = np.minimum(ns, 4) / 4
    L.append(f"Pool oracle (perfect ranking of the 64): p@4 {orc.mean():.3f} -> 1 - p@4 {1 - orc.mean():.3f}; "
             f"instances with 0 successes in the pool {int((ns == 0).sum())} / {len(ns)}; with < 4: {int((ns < 4).sum())}.")
    L.append("So the pre-registered absolute threshold 1 - p@4 <= 0.60 is reachable only by near-perfect ranking "
             f"(c_true, the critic on TRUE end latents, gets {1 - per_inst(df, 'c_true', 4).mean():.3f}).\n")
    L.append("## Paired instance bootstrap vs c_wm (10k reps, 75 instances)\n")
    L.append("| score | k | p@k | c_wm p@k | diff [95% CI] | P(diff <= 0) |")
    L.append("|---|---|---|---|---|---|")
    for col in ("arg_obs", "arg_priv", "arg_min", "arg_true", "c_true"):
        for k in (1, 4):
            a, b = per_inst(df, col, k), per_inst(df, "c_wm", k)
            d = (a - b).values
            bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
            L.append(f"| {col} | {k} | {a.mean():.3f} | {b.mean():.3f} | {d.mean():+.3f} [{np.quantile(bs, .025):+.3f}, "
                     f"{np.quantile(bs, .975):+.3f}] | {(bs <= 0).mean():.4f} |")
    # where do the top-4 picks come from (source of the candidate in verif_m5b)
    L.append("\n## Top-4 picks by candidate source (share) and success of those picks\n")
    L.append("| score | random share | WM v1-picked share | SR of picks |")
    L.append("|---|---|---|---|")
    for col in ("c_wm", "arg_obs", "arg_min", "c_true"):
        t = df.sort_values(col, ascending=False).groupby("instance_id").head(4)
        L.append(f"| {col} | {(t.source == 'random').mean():.2f} | {(t.source != 'random').mean():.2f} | {t.success.mean():.3f} |")
    # calibration bins
    L.append("\n## Calibration (all 4800): mean score vs SR per score bin\n")
    L.append("| score | bin | n | mean score | SR |")
    L.append("|---|---|---|---|---|")
    for col in ("c_wm", "arg_obs", "arg_min"):
        b = pd.cut(df[col], [0, .05, .1, .2, .3, .5, 1.0], include_lowest=True)
        for iv, g in df.groupby(b, observed=True):
            L.append(f"| {col} | {iv} | {len(g)} | {g[col].mean():.3f} | {g.success.mean():.3f} |")
    (OUT / "g0_diag.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
