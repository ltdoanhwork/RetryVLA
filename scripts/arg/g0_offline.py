#!/usr/bin/env python
"""ARG gate G0 (PLAN "ARG"; deviations NOTES 2026-12-07 07:30 UTC). 0 new sim.

python -m scripts.arg.g0_offline [--out runs/_analysis/arg]

On the 75 E1 held-out instances (group-disjoint from the bank), each with 64 verified verif_m5b candidates
(16 random + 48 picked by WM v1's own search; real pi-continuation success known), compare candidate scores:
  c_wm        C^pi v2 on the WM v1-IMAGINED end state                     (reference = what we do now)
  arg_obs     ARG c_hat(sigma_hat), sigma_hat = RGR GeomHead(WM v1 imagined end)   (M1, observation-only)
  arg_priv    ARG c_hat(sigma_hat), sigma_hat = ObjDyn(privileged t = 0 state, actions)  (M2)
  arg_min     min(arg_obs, arg_priv)                                      (R7 veto)
  arg_true    ARG c_hat(TRUE end sigma)   (upper bound of the node idea; not available at search time)
  c_true      C^pi v2 on the TRUE end latent (reference upper bound)
Metrics: AUC vs real success, p@1 / p@4, FP = P(fail | score > 0.5), gap = mean score - SR of the top-4, and the
selection-pressure curve over random subsets N in {8, 16, 32, 64} (200 draws / instance).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from retryvla import REPO_ROOT
from retryvla.search.arg import SPLIT, Competence, end_index, load_bank, sigma
from retryvla.utils import setup_logging

log = logging.getLogger("arg_g0")
SCORES = ("c_wm", "arg_obs", "arg_priv", "arg_min", "arg_true", "c_true")


def auc(s, y) -> float:
    s, y = np.asarray(s, float), np.asarray(y, bool)
    if y.all() or (~y).all():
        return float("nan")
    r = pd.Series(s).rank().values
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


@torch.no_grad()
def imagined_geom(dev) -> dict:
    """Per held-out instance: GeomHead on WM v1 imagined end + ObjDyn end geometry, true end geometry."""
    from retryvla.critic.train_critic import load_wm
    from retryvla.geom.head import load_head
    from retryvla.wm.train_wm_e1 import BIN, CONT, pc_stats
    from scripts.e2.objdyn import ObjDyn

    hp = REPO_ROOT / "data/geom/latest_geom_head.txt"
    head = load_head(hp.read_text().strip() if hp.exists() else
                     str(REPO_ROOT / "runs/20261108-173840_RGR_geom_head/geom_head.pt"), dev)
    wm, norm, _ = load_wm((REPO_ROOT / "data/wm/latest_wm.txt").read_text().strip(), dev)
    ck = torch.load(REPO_ROOT / "runs/_analysis/e2/objdyn.pt", weights_only=False, map_location=dev)
    od = ObjDyn().to(dev).eval(); od.load_state_dict(ck["objdyn"])
    N_ = {k: v.to(dev) for k, v in ck["norm"].items()}
    cont_pos = {d: i for i, d in enumerate(CONT)}
    held = json.loads(SPLIT.read_text())["heldout"]
    out = {}
    for iid in held:
        v = torch.load(REPO_ROOT / "data/wm/verif_m5b" / f"{iid}.pt", weights_only=False)
        c3 = torch.load(REPO_ROOT / "data/critic3d/verif_m5b" / f"{iid}.pt", weights_only=False)
        z, q = norm.z(v["z"].float().to(dev)), norm.q(v["q"].float().to(dev))
        lv = torch.as_tensor(end_index(v["valid"]), device=dev)
        A = v["actions"].float().to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, _, _, zs, qs = wm.rollout(z[:, 0], q[:, 0], A)
        Zs, Qs = torch.stack(zs, 1).float(), torch.stack(qs, 1).float()
        ar = torch.arange(len(z), device=dev)
        hi = (lv - 1).clamp_min(0)
        g_obs = head.predict(Zs[ar, hi], Qs[ar, hi]).cpu().numpy()
        # ObjDyn (privileged start state)
        st, _ = pc_stats(c3["pc"][:, :1], c3["pcl"][:, :1])
        x0 = (torch.cat([st[:, 0], c3["sym"][:, 0].float()], -1).to(dev) - N_["xm"]) / N_["xs"]
        q0 = (v["q"][:, 0].float().to(dev) - N_["qm"]) / N_["qs"]
        ps, _ = od(x0, q0, A)
        e = ps[:, -1]
        g_od = torch.zeros(len(e), 25, device=dev)
        g_od[:, BIN] = torch.sigmoid(e[:, BIN])
        cm, cs = N_["cm"], N_["cs"]
        for d in CONT:
            g_od[:, d] = e[:, d] * cs[cont_pos[d]] + cm[cont_pos[d]]
        sym = c3["sym"].float().numpy()
        lvn = np.minimum(lv.cpu().numpy(), sym.shape[1] - 1)
        out[iid] = {"task": v["task"], "success": v["success"].bool().numpy(), "source": list(v["source"]),
                    "g_obs": g_obs[:, :16], "g_od": g_od[:, :16].cpu().numpy(),
                    "g_true": sym[np.arange(len(sym)), lvn, :16], "g0": sym[:, 0, :16]}
    return out


def top_metrics(df: pd.DataFrame, col: str, k: int = 4) -> dict:
    p1, pk, gap, sel = [], [], [], []
    for _, g in df.groupby("instance_id"):
        t = g.sort_values(col, ascending=False)
        p1.append(t.success.iloc[0]); pk.append(t.success.head(k).mean())
        gap.append(t[col].head(k).mean() - t.success.head(k).mean())
    pos = df[df[col] > 0.5]
    return {"auc": auc(df[col], df.success), "p@1": float(np.mean(p1)), "p@4": float(np.mean(pk)),
            "gap_top4": float(np.mean(gap)), "fp>0.5": float(1 - pos.success.mean()) if len(pos) else float("nan"),
            "n>0.5": int(len(pos)), "mean_score": float(df[col].mean())}


def pressure_curve(df: pd.DataFrame, col: str, Ns=(8, 16, 32, 64), draws: int = 200, k: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    res = {}
    for N in Ns:
        gaps, ps, sc = [], [], []
        for _, g in df.groupby("instance_id"):
            s, y = g[col].values, g.success.values.astype(float)
            n = len(s)
            for _ in range(draws if N < n else 1):
                j = rng.choice(n, min(N, n), replace=False)
                t = j[np.argsort(-s[j])[:k]]
                gaps.append(s[t].mean() - y[t].mean()); ps.append(y[t].mean()); sc.append(s[t].mean())
        res[N] = {"gap": float(np.mean(gaps)), "p@4": float(np.mean(ps)), "score": float(np.mean(sc))}
    return res


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/_analysis/arg")
    ap.add_argument("--k", type=int, default=32)
    a = ap.parse_args()
    out = REPO_ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    bank = load_bank(cache=REPO_ROOT / "data/arg/bank_e1.npz")
    comp = Competence(bank, k=a.k, dev="cuda")
    geo = imagined_geom(dev)
    rows = pd.read_parquet(REPO_ROOT / "runs/_analysis/wm_optimism/cache/rows.parquet")
    rows = rows[rows.dir == "verif_m5b"][["file", "k", "c_wm", "c_true"]].rename(columns={"file": "instance_id"})
    recs = []
    for iid, d in geo.items():
        t = d["task"]
        c_obs = comp(t, sigma(d["g_obs"])); c_od = comp(t, sigma(d["g_od"])); c_tr = comp(t, sigma(d["g_true"]))
        for k in range(len(c_obs)):
            recs.append({"instance_id": iid, "k": k, "task": t, "source": d["source"][k], "success": bool(d["success"][k]),
                         "arg_obs": c_obs[k], "arg_priv": c_od[k], "arg_min": min(c_obs[k], c_od[k]), "arg_true": c_tr[k]})
    df = pd.DataFrame(recs).merge(rows, on=["instance_id", "k"], how="left")
    df.to_parquet(out / "g0_rows.parquet")
    L = [f"# ARG G0 (offline, 0 new sim): {df.instance_id.nunique()} held-out instances, {len(df)} verified candidates\n",
         f"Bank: {len(bank.succ)} bridges (held-out groups excluded), success {bank.succ.mean():.3f}; kNN k = {a.k}.\n",
         "## Ranking quality on all 64 candidates / instance\n",
         "| score | AUC | p@1 | p@4 | gap top-4 (score - SR) | FP (score > 0.5) | n > 0.5 | mean score |",
         "|---|---|---|---|---|---|---|---|"]
    met = {}
    for c in SCORES:
        m = top_metrics(df.dropna(subset=[c]), c); met[c] = m
        L.append(f"| {c} | {m['auc']:.3f} | {m['p@1']:.3f} | {m['p@4']:.3f} | {m['gap_top4']:+.3f} | {m['fp>0.5']:.3f} | "
                 f"{m['n>0.5']} | {m['mean_score']:.3f} |")
    L += ["\nRandom-only subset (16 / instance, never selected by any WM):\n", "| score | AUC | gap top-4 |", "|---|---|---|"]
    rnd = df[df.source == "random"]
    for c in SCORES:
        m = top_metrics(rnd.dropna(subset=[c]), c)
        L.append(f"| {c} | {m['auc']:.3f} | {m['gap_top4']:+.3f} |")
    L += ["\n## Selection-pressure curve (random subsets of the 64, top-4 by score)\n",
          "| score | " + " | ".join(f"N={n} gap / p@4" for n in (8, 16, 32, 64)) + " | gap growth 8 -> 64 |",
          "|---|" + "---|" * 5]
    curves = {}
    for c in SCORES:
        cv = pressure_curve(df.dropna(subset=[c]), c); curves[c] = cv
        L.append(f"| {c} | " + " | ".join(f"{cv[n]['gap']:+.3f} / {cv[n]['p@4']:.3f}" for n in (8, 16, 32, 64))
                 + f" | {cv[64]['gap'] - cv[8]['gap']:+.3f} |")
    # pre-registered G0 rule (NOTES deviation: N_max = 64, FP as 1 - p@4)
    ref = curves["c_wm"]
    verdict = {}
    for c in ("arg_obs", "arg_priv", "arg_min"):
        cv = curves[c]
        fp = 1 - cv[64]["p@4"]
        growth, growth_ref = cv[64]["gap"] - cv[8]["gap"], ref[64]["gap"] - ref[8]["gap"]
        ok = fp <= 0.60 and growth <= 0.5 * max(growth_ref, 1e-9) and cv[64]["p@4"] >= ref[64]["p@4"]
        verdict[c] = {"fp(1-p@4)": fp, "growth": growth, "growth_ref": growth_ref, "p@4": cv[64]["p@4"],
                      "p@4_ref": ref[64]["p@4"], "PASS": bool(ok)}
        L.append(f"\nG0 {c}: 1 - p@4 {fp:.3f} (<= 0.60), gap growth {growth:+.3f} vs C^pi {growth_ref:+.3f} (<= half), "
                 f"p@4 {cv[64]['p@4']:.3f} vs {ref[64]['p@4']:.3f} -> **{'PASS' if ok else 'FAIL'}**")
    (out / "g0.md").write_text("\n".join(L) + "\n")
    (out / "g0.json").write_text(json.dumps({"metrics": met, "curves": curves, "verdict": verdict}, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
