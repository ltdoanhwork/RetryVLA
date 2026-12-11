#!/usr/bin/env python
"""ARG distillation data (PLAN "ARG" G3, run on user request 2026-12-10 before G1 / G2 finished; NOTES entry).

python -m scripts.arg.gen_bank --shard 0 --num_shards 8 [--workers 10]

The 256 M5b TRAIN failure instances (= where pi1's 208 trajectories come from), exact snapshots restored as M5b.
Per instance (arm M1 ARG-obs, the PLAN primary): sigma_f from the RGR GeomHead on the REAL frame 0, ARG routes
(recorded-edge transfers + reach-to-anchor) from a bank of real verified bridges with the instance's OWN failure
group left out, ranked by arg_obs (c_hat of the GeomHead signature of the WM v1 imagined end) - roughness, diverse
top-16 (= wm_diverse's 16 verifications), bridge 50 + SmolVLA continuation 300, seed crc32(instance) + slot.
Successes (<= 4 / instance, by score, = m5b max_trajs_per_instance) -> RecoveryWriter
data/recovery/arg/s<shard>/arg_obs; per-instance stats -> data/recovery/arg/s<shard>/stats.jsonl; DONE marker.
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import time
import zlib
from pathlib import Path

import numpy as np
import torch

from retryvla import REPO_ROOT
from retryvla.config import load_config
from retryvla.data.recovery_writer import RecoveryWriter
from retryvla.envs.vec import SimPool
from retryvla.eval.rollout import Job, run_jobs_resilient
from retryvla.search.arg import Competence, calibrate_gain, group, load_bank, propose, sigma
from retryvla.search.cem import roughness
from retryvla.search.wm_search import diverse_ranking
from retryvla.utils import setup_logging
from scripts.arg.online import CONT, H, Scorer
from scripts.e1.pools import CFG, restore

log = logging.getLogger("arg_gen")
OUT = REPO_ROOT / "data/recovery/arg"
B, KEEP = 16, 4


def instances() -> list[str]:
    ids = set()
    for f in glob.glob(str(REPO_ROOT / "data/recovery/m5b/s*/p0/wm_diverse/retryvla/instances.jsonl")):
        ids |= {json.loads(l)["instance_id"] for l in open(f) if l.strip()}
    return sorted(ids)


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--num_shards", type=int, default=8)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--max", type=int, default=0, help="smoke test: first n instances of the shard")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out) / f"s{a.shard}"
    if (out / "DONE").exists():
        log.info("done %s", out); return
    out.mkdir(parents=True, exist_ok=True)
    ids = instances()[a.shard::a.num_shards]
    if a.max:
        ids = ids[: a.max]
    cfg = load_config(CFG)
    dev = torch.device("cuda")
    bank = load_bank(exclude_groups=set(), cache=REPO_ROOT / "data/arg/bank_all.npz")
    comp = Competence(bank, k=32, dev="cuda")
    gain = calibrate_gain(bank)
    sc = Scorer(dev)
    from retryvla.policy import SmolVLAWrapper
    policy = SmolVLAWrapper(cfg.policy.path, cfg.policy.device, cfg.policy.n_action_steps)
    writer = RecoveryWriter(out / "arg_obs", overwrite=True, write_retries=8)
    stats = open(out / "stats.jsonl", "w")
    log.info("shard %d: %d instances, bank %d bridges, gain %s", a.shard, len(ids), len(bank.succ), np.round(gain, 4))
    t0 = time.time()
    with SimPool(a.workers, int(cfg.env.resolution)) as pool:
        got = restore(pool, cfg, set(ids))
        log.info("restored %d / %d snapshots", len(got), len(ids))
        for n, iid in enumerate(ids):
            if iid not in got:
                log.warning("no snapshot %s", iid); continue
            job, r0 = got[iid]
            task, bddl, snap = job.task, job.load_kwargs["bddl"], r0.load_out["snapshot"]
            z0, q0 = sc.rk.encode(r0.load_out["obs0"])
            g_f = sc.head.predict(z0, q0).cpu().numpy()[0, :16]
            seed = zlib.crc32(iid.encode()) % (2**31)
            P = propose(bank, comp, task, g_f, g_f[7:10], gain, seed=seed, exclude=group(iid))
            if len(P["actions"]) == 0:
                writer.add_instance(iid, {"task": task, "arm": "arg_obs"})
                stats.write(json.dumps({"instance_id": iid, "hits": 0, "solved": False, "n_written": 0,
                                        "skipped": "no bank node of this task outside its own failure group"}) + "\n")
                stats.flush()
                log.warning("[%d/%d] %s: SKIPPED (no out-of-group node for this task)", n + 1, len(ids), iid[-40:])
                continue
            c_wm, g_obs, zf = sc.imagine(z0, q0, task, P["actions"])
            s_obs = comp(task, sigma(g_obs), exclude=group(iid))
            J = s_obs - roughness(P["actions"])
            pk = diverse_ranking(J, zf, B, seed=seed)
            jobs = [Job("restore_snapshot", dict(bddl=bddl, snap=snap), task=task, max_steps=H + CONT,
                        prefix=P["actions"][k], record="success", policy_seed=(seed + j) % (2**31 - 1))
                    for j, k in enumerate(pk)]
            res = run_jobs_resilient(pool, policy, jobs, retries=2, noise_scale=float(cfg.policy.noise_scale),
                                     desc="verify")
            succ = np.array([r.success for r in res], bool)
            writer.add_instance(iid, {"task": task, "arm": "arg_obs"})
            order = [j for j in np.argsort(-s_obs[pk]) if succ[j]][:KEEP]
            for j in order:
                k = pk[j]
                writer.add_trajectory(res[j].record, task, iid,
                                      {"score": float(s_obs[k]), "pred_value": float(s_obs[k]), "c_wm": float(c_wm[k]),
                                       "kind": str(P["kind"][k]), "arm": "arg_obs",
                                       "grip_flips": int(np.sum(np.diff(np.sign(P["actions"][k][:, 6])) != 0)),
                                       "success_step": -1 if res[j].success_step is None else int(res[j].success_step)})
                res[j].record = None
            stats.write(json.dumps({"instance_id": iid, "hits": int(succ.sum()), "solved": bool(succ.any()),
                                    "n_written": len(order), "kinds": [str(P["kind"][k]) for k in pk],
                                    "succ": succ.tolist(), "score": [float(s_obs[k]) for k in pk],
                                    "c_wm": [float(c_wm[k]) for k in pk],
                                    "rough": [float(x) for x in roughness(P["actions"][pk])],
                                    "sim_steps": int(sum(int(r.steps) for r in res))}) + "\n")
            stats.flush()
            log.info("[%d/%d] %s: hits %d / %d, written %d, ep total %d (%.0f s)", n + 1, len(ids), iid[-40:],
                     int(succ.sum()), len(res), len(order), writer.n_episodes, time.time() - t0)
    stats.close()
    (out / "DONE").write_text(f"{writer.n_episodes} episodes\n")


if __name__ == "__main__":
    main()
