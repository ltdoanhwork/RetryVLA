#!/usr/bin/env python
"""ARG gate G1 (online; pre-registration NOTES 2026-12-07 07:55 UTC).

python -m scripts.arg.online [--n 8] [--workers 12]          (resumable: one file per instance in data/arg/g1)

Per E1 held-out instance (exact failure snapshot from data/wm/e1/pools):
  candidates  ARG routes = recorded-edge transfers + reach-to-anchor routes (retryvla.search.arg.propose), built
              from sigma_f privileged (priv set) or from the RGR GeomHead on the real frame 0 (obs set)
  scores      arg_obs = c_hat(GeomHead(WM v1 imagined end)), arg_priv = c_hat(ObjDyn end), arg_min = min,
              c_wm = C^pi v2 (WM v1 imagined end), prior = graph prior (no WM)
  arms        M1 obs set by arg_obs; M2 priv set by arg_min; A1 priv set by prior; A2 priv set by c_wm
              (diverse top-16 on the imagined end feature, J = score - roughness as every WM arm)
  verify      bridge (50) + SmolVLA continuation (300), seed crc32(instance) + slot; sym at t = 50 + images at
              t = 0 / 50 -> TRUE end sigma, arg_true, C^pi on the true end latent
"""

from __future__ import annotations

import argparse
import json
import logging
import time
import zlib
from pathlib import Path

import numpy as np
import torch

from retryvla import REPO_ROOT
from retryvla.config import load_config
from retryvla.envs.vec import SimPool
from retryvla.eval.rollout import Job, run_jobs_resilient
from retryvla.search.arg import SPLIT, Competence, calibrate_gain, load_bank, propose, sigma
from retryvla.search.cem import roughness
from retryvla.search.wm_search import WMCriticRanker, diverse_ranking
from retryvla.utils import setup_logging

log = logging.getLogger("arg_g1")
OUT = REPO_ROOT / "data/arg/g1"
POOLS = REPO_ROOT / "data/wm/e1/pools"
CFG = "configs/exp/rq3_verifier_sweep.yaml"
H, CONT, B = 50, 300, 16
REC = {"stride": 50, "img_until": 50, "rich": {"every": 50, "pc_at": [], "pc_every": 0, "res": 64}}


class Scorer:
    def __init__(self, dev):
        from retryvla.geom.head import load_head
        from scripts.e2.objdyn import CSym, ObjDyn  # noqa: F401

        self.dev = dev
        self.rk = WMCriticRanker((REPO_ROOT / "data/wm/latest_wm.txt").read_text().strip(),
                                 (REPO_ROOT / "data/wm/latest_critic_v2.txt").read_text().strip(),
                                 "facebook/dinov2-small", 6, dev, 0.0, 1.0)
        hp = REPO_ROOT / "data/geom/latest_geom_head.txt"
        self.head = load_head(hp.read_text().strip() if hp.exists() else
                              str(REPO_ROOT / "runs/20261108-173840_RGR_geom_head/geom_head.pt"), dev)
        ck = torch.load(REPO_ROOT / "runs/_analysis/e2/objdyn.pt", weights_only=False, map_location=dev)
        self.od = ObjDyn().to(dev).eval(); self.od.load_state_dict(ck["objdyn"])
        self.N = {k: v.to(dev) for k, v in ck["norm"].items()}

    @torch.no_grad()
    def imagine(self, z0, q0, task, A, bs=256):
        """-> c_wm, g_obs [N,16] (GeomHead on the imagined end), zfeat."""
        C, G, ZF = [], [], []
        tid = self.rk.vocab.get(task, 0)
        for i in range(0, len(A), bs):
            a = torch.as_tensor(A[i: i + bs], device=self.dev)
            n = len(a)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                zH, qH, _, _, _ = self.rk.wm.rollout(z0.expand(n, -1, -1), q0.expand(n, -1), a)
                c = torch.sigmoid(self.rk.critic.logits(zH.float(), qH.float(),
                                                        torch.full((n,), tid, device=self.dev, dtype=torch.long)))
            C.append(c.float().cpu().numpy())
            G.append(self.head.predict(zH.float(), qH.float()).cpu().numpy()[:, :16])
            ZF.append(torch.cat([zH.float().mean(1), qH.float()], 1).cpu().numpy())
        return np.concatenate(C), np.concatenate(G), np.concatenate(ZF)

    @torch.no_grad()
    def objdyn(self, iid, A):
        from retryvla.wm.train_wm_e1 import BIN, CONT as CD, pc_stats

        c3 = torch.load(REPO_ROOT / f"data/critic3d/verif_m5b/{iid}.pt", weights_only=False)
        v = torch.load(REPO_ROOT / f"data/wm/verif_m5b/{iid}.pt", weights_only=False)
        st, _ = pc_stats(c3["pc"][:1, :1], c3["pcl"][:1, :1])
        x0 = ((torch.cat([st[0, 0], c3["sym"][0, 0].float()]).to(self.dev) - self.N["xm"]) / self.N["xs"])[None]
        q0 = ((v["q"][0, 0].float().to(self.dev) - self.N["qm"]) / self.N["qs"])[None]
        out = []
        for i in range(0, len(A), 512):
            a = torch.as_tensor(A[i: i + 512], device=self.dev)
            ps, _ = self.od(x0.expand(len(a), -1), q0.expand(len(a), -1), a)
            e = ps[:, -1]
            g = torch.zeros(len(e), 25, device=self.dev)
            g[:, BIN] = torch.sigmoid(e[:, BIN])
            for j, d in enumerate(CD):
                g[:, d] = e[:, d] * self.N["cs"][j] + self.N["cm"][j]
            out.append(g[:, :16].cpu().numpy())
        return np.concatenate(out), c3["sym"][0, 0, :16].float().numpy()


def flips(a: np.ndarray) -> np.ndarray:
    g = np.sign(a[..., 6])
    return (np.diff(g, axis=-1) != 0).sum(-1)


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0, help="first n held-out instances (0 = all 75)")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config(CFG)
    dev = torch.device("cuda")
    bank = load_bank(cache=REPO_ROOT / "data/arg/bank_e1.npz")
    comp = Competence(bank, k=32, dev="cuda")
    gain = calibrate_gain(bank)
    log.info("OSC gain (m / unit / step): %s", np.round(gain, 5))
    sc = Scorer(dev)
    from retryvla.policy import SmolVLAWrapper
    policy = SmolVLAWrapper(cfg.policy.path, cfg.policy.device, cfg.policy.n_action_steps)
    held = json.loads(SPLIT.read_text())["heldout"]
    if a.n:
        held = held[: a.n]
    todo = [i for i in held if not (OUT / f"{i}.pt").exists()]
    log.info("%d / %d instances to run", len(todo), len(held))
    t0 = time.time()
    with SimPool(a.workers, int(cfg.env.resolution)) as pool:
        for n, iid in enumerate(todo):
            p = torch.load(POOLS / f"{iid}.pt", weights_only=False)
            task, z0, q0 = p["task"], p["z0"].float().to(dev), p["q0"].float().to(dev)
            seed = zlib.crc32(iid.encode()) % (2**31)
            # sigma_f: privileged vs observation-only (GeomHead on the REAL frame 0)
            A_dummy = np.zeros((1, H, 7), np.float32)
            _, g_f_priv = sc.objdyn(iid, A_dummy)
            g_f_obs = sc.head.predict(z0, q0).cpu().numpy()[0, :16]
            sets = {}
            for name, g_f in (("priv", g_f_priv), ("obs", g_f_obs)):
                P = propose(bank, comp, task, g_f, g_f[7:10], gain, seed=seed)
                c_wm, g_obs, zf = sc.imagine(z0, q0, task, P["actions"])
                g_od, _ = sc.objdyn(iid, P["actions"])
                P.update(c_wm=c_wm, arg_obs=comp(task, sigma(g_obs)), arg_priv=comp(task, sigma(g_od)), zfeat=zf,
                         rough=roughness(P["actions"]), g_obs=g_obs, g_od=g_od)
                P["arg_min"] = np.minimum(P["arg_obs"], P["arg_priv"])
                sets[name] = P
            arms = {"M1": ("obs", "arg_obs"), "M2": ("priv", "arg_min"), "A1": ("priv", "prior"), "A2": ("priv", "c_wm")}
            picks = {}
            for arm, (s, col) in arms.items():
                P = sets[s]
                J = P[col] - P["rough"]
                picks[arm] = (s, diverse_ranking(J, P["zfeat"], B, seed=seed))
            # unique (set, candidate, slot) -> one verification
            uniq, jobs = {}, []
            for arm, (s, idx) in picks.items():
                for j, k in enumerate(idx):
                    key = (s, int(k), j)
                    if key in uniq:
                        continue
                    uniq[key] = len(jobs)
                    jobs.append(Job("restore_snapshot", dict(bddl=p["bddl"], snap=p["snapshot"]), task=task,
                                    max_steps=H + CONT, prefix=sets[s]["actions"][k], record="all",
                                    policy_seed=(seed + j) % (2**31 - 1), record_cfg=REC))
            res = run_jobs_resilient(pool, policy, jobs, retries=2, noise_scale=float(cfg.policy.noise_scale),
                                     desc="verify")
            # true end state at t = 50: sym (rich) + C^pi on the true end latent
            g_true, imgs_a, imgs_w, st = [], [], [], []
            for r in res:
                rr = r.record["rich"]
                tt = list(rr["t"])
                k50 = tt.index(50) if 50 in tt else len(tt) - 1
                g_true.append(np.asarray(rr["sym"][k50], np.float32)[:16])
                it = list(r.record["img_t"])
                if 50 in it:
                    j_ = it.index(50)
                    imgs_a.append(r.record["image"][j_]); imgs_w.append(r.record["image2"][j_])
                    st.append(r.record["state"][50])
                else:
                    imgs_a.append(r.record["final_image"]); imgs_w.append(r.record["final_image2"])
                    st.append(r.record["final_state"])
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                za = sc.rk.enc.encode_images(torch.as_tensor(np.stack(imgs_a), device=dev))
                zw = sc.rk.enc.encode_images(torch.as_tensor(np.stack(imgs_w), device=dev))
            zt = sc.rk.norm.z(torch.cat([za, zw], 1).float())
            qt = sc.rk.norm.q(torch.as_tensor(np.stack(st).astype(np.float32), device=dev))
            tid = sc.rk.vocab.get(task, 0)
            with torch.no_grad():
                c_true = torch.sigmoid(sc.rk.critic.logits(zt, qt, torch.full((len(zt),), tid, device=dev,
                                                                              dtype=torch.long))).float().cpu().numpy()
            g_true = np.stack(g_true)
            arg_true = comp(task, sigma(g_true))
            rows = []
            for arm, (s, idx) in picks.items():
                P = sets[s]
                for j, k in enumerate(idx):
                    u = uniq[(s, int(k), j)]
                    r = res[u]
                    rows.append({"instance_id": iid, "task": task, "arm": arm, "slot": j, "set": s, "cand": int(k),
                                 "kind": str(P["kind"][k]), "success": bool(r.success),
                                 "prefix_success": bool(r.prefix_success), "steps": int(r.steps),
                                 "score": float(P[arms[arm][1]][k]), "c_wm": float(P["c_wm"][k]),
                                 "arg_obs": float(P["arg_obs"][k]), "arg_priv": float(P["arg_priv"][k]),
                                 "arg_min": float(P["arg_min"][k]), "prior": float(P["prior"][k]),
                                 "arg_true": float(arg_true[u]), "c_true": float(c_true[u]),
                                 "rough": float(P["rough"][k]), "flips": int(flips(P["actions"][k])),
                                 "uid": u})
            torch.save({"rows": rows, "n_candidates": {s: len(sets[s]["actions"]) for s in sets},
                        "n_verified": len(jobs), "g_f_priv": g_f_priv, "g_f_obs": g_f_obs, "g_true": g_true,
                        "actions": {s: sets[s]["actions"] for s in sets}, "kind": {s: sets[s]["kind"] for s in sets}},
                       OUT / f"{iid}.pt")
            sr = {arm: np.mean([x["success"] for x in rows if x["arm"] == arm]) for arm in arms}
            log.info("[%d/%d] %s: %d cands, %d verified, SR %s (%.0f s)", n + 1, len(todo), iid[-45:],
                     len(sets["priv"]["actions"]), len(jobs), {k: round(float(v), 3) for k, v in sr.items()},
                     time.time() - t0)


if __name__ == "__main__":
    main()
