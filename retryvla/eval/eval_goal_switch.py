"""X2 (SOLUTIONS_TRAINING_2026-11-27 section 4): oracle-gated switch Original -> policy P on LIBERO-Goal val.

python -m retryvla.eval.eval_goal_switch --orig runs/goal_rsi/orig_s7/ckpt_02000 --p_ckpt <ckpt P> --p_name g2physns \
    --trigger T1 --out runs/goal_rsi/x2/s7_T1_g2physns [--policy_salt reroll] [--workers 8]

Uses Original's own val rollouts (`<orig>/eval_val_ev/{actions.npz, episodes.jsonl, events.jsonl}`, policy seed 7,
E-v1 events). Per val episode:
- T1 (oracle, primary): trigger = step of the FIRST E-v1 event (any type; events are only scanned before success).
- T2 (deployable, secondary): trigger = step 150 if the episode is still running at 150 (steps > 150).
Episodes without a trigger keep Original's outcome (same model, same seed, deterministic up to the trigger).
Triggered episodes: restore the init state (10 settle steps), replay Original's actions[:t] open-loop (bit-exact),
then P acts alone for <= 300 - t steps; policy seed = crc32(scene|trigger|salt). SR_switch(P) = (#untriggered
Original successes + #triggered P successes) / 100. Writes episodes.jsonl + summary.json.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import zlib
from pathlib import Path

import h5py
import numpy as np

from retryvla import REPO_ROOT
from retryvla.envs.vec import SimPool
from retryvla.eval.rollout import Job, run_jobs


def triggers(orig: Path, trig: str) -> tuple[list[dict], dict]:
    d = orig / "eval_val_ev"
    eps = {json.loads(l)["scene"]: json.loads(l) for l in open(d / "episodes.jsonl") if l.strip()}
    evs = {json.loads(l)["scene"]: json.loads(l) for l in open(d / "events.jsonl") if l.strip()}
    out = {}
    for sc, e in eps.items():
        t = None
        if trig == "T1":
            ev = evs[sc]["events"]
            if ev:
                t = int(min(x["t"] for x in ev))
        elif trig == "T2":
            if int(e["steps"]) > 150:
                t = 150
        else:
            raise ValueError(trig)
        out[sc] = t
    return list(eps.values()), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True)
    ap.add_argument("--p_ckpt", required=True)
    ap.add_argument("--p_name", required=True)
    ap.add_argument("--trigger", required=True, choices=["T1", "T2"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--policy_salt", default="switch")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max_steps", type=int, default=300)
    ap.add_argument("--max_jobs", type=int, default=0, help="smoke only")
    a = ap.parse_args()
    from libero.libero import get_libero_path

    from retryvla.policy.pi0_wrapper import Pi0Wrapper

    out = Path(a.out)
    if (out / "summary.json").exists():
        print("exists", out); return
    out.mkdir(parents=True, exist_ok=True)
    orig = Path(a.orig)
    eps, trig = triggers(orig, a.trigger)
    acts = np.load(orig / "eval_val_ev" / "actions.npz")
    sp = json.loads((REPO_ROOT / "data/splits/goal_rsi_v1.json").read_text())
    jobs = []
    for e in eps:
        t = trig[e["scene"]]
        if t is None:
            continue
        v = sp["tasks"][e["task"]]
        assert int(e["demo"]) in v["val"]
        with h5py.File(v["hdf5"]) as h:
            dd = h[f"data/demo_{e['demo']}"]
            init = np.asarray(dd.attrs["init_state"]) if "init_state" in dd.attrs else np.asarray(dd["states"][0])
        pre = acts[e["scene"]][:t]
        assert len(pre) == t, (e["scene"], len(pre), t)
        bddl = os.path.join(get_libero_path("bddl_files"), "libero_goal", f"{e['task']}.bddl")
        jobs.append(Job("load_init_state", dict(bddl=bddl, state=init, num_steps_wait=10, seed=0, return_snapshot=False),
                        task=v["language"], max_steps=a.max_steps, prefix=pre,
                        policy_seed=zlib.crc32(f"{e['scene']}|{a.trigger}|{a.policy_salt}".encode()) % (2**31 - 1),
                        meta={"scene": e["scene"], "task": e["task"], "t": t, "orig_success": bool(e["success"])}))
    if a.max_jobs:
        jobs = jobs[: a.max_jobs]
    print(f"[x2] {a.trigger} {a.p_name}: {len(jobs)} triggered episodes / {len(eps)}", flush=True)
    policy = Pi0Wrapper(a.p_ckpt, n_action_steps=5)
    t0 = time.time()
    with SimPool(a.workers, 128) as pool:
        res = run_jobs(pool, policy, jobs, desc=f"x2_{a.trigger}_{a.p_name}")
    rows = [{**r.meta, "success": bool(r.success), "steps": int(r.steps), "prefix_success": bool(r.prefix_success)}
            for r in res]
    trig_scenes = {r["scene"] for r in rows}
    untrig_succ = sum(bool(e["success"]) for e in eps if e["scene"] not in trig_scenes)
    p_succ = sum(r["success"] for r in rows)
    orig_trig_succ = sum(r["orig_success"] for r in rows)
    summ = {"orig": a.orig, "p_ckpt": a.p_ckpt, "p_name": a.p_name, "trigger": a.trigger, "policy_salt": a.policy_salt,
            "n": len(eps), "n_triggered": len(rows), "untriggered_successes": untrig_succ,
            "triggered_p_successes": int(p_succ), "triggered_orig_successes": int(orig_trig_succ),
            "sr_orig": float(np.mean([bool(e["success"]) for e in eps])),
            "sr_switch": (untrig_succ + p_succ) / len(eps),
            "fixed": int(sum(r["success"] and not r["orig_success"] for r in rows)),
            "broken": int(sum(r["orig_success"] and not r["success"] for r in rows)),
            "wall_s": time.time() - t0}
    for k in range(12):
        try:
            with open(out / "episodes.jsonl", "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            (out / "summary.json").write_text(json.dumps(summ, indent=1))
            break
        except OSError as e:
            print(f"write failed ({e}), retry in 5 min", flush=True)
            time.sleep(300)
    print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
