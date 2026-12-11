"""ARG: Anchored Recovery Graph (PLAN "ARG", evidence docs/research/WM_DESIGN_EVIDENCE.md).

The WM never scores an imagined state with C^pi. Instead:
  * nodes   = REAL end states of already verified bridges (bank), each with the REAL outcome of the frozen pi
              continuing from it; competence of a signature sigma = Wilson lower bound over its kNN nodes of the
              same task, times a distance pessimism factor (far from every real node -> low score);
  * edges   = recorded bridges (start sigma -> end sigma, real actions, real outcome);
  * routes  = recorded-edge transfers + reach-to-anchor waypoint routes in the current object frame;
  * the WM only answers a local question: where does this 50-step route end (sigma_hat via GeomHead / ObjDyn)?

sigma (12-d, task-relative, GEOM_KEYS only so the observation-only GeomHead can predict it):
  eef - obj (3), obj - goal (3), obj_upz, grip_open, d_grip_obj, finger_obj_contact, obj_lift, off_table.
"""

from __future__ import annotations

import glob
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from retryvla import REPO_ROOT
from retryvla.geom.features import IDX

log = logging.getLogger("arg")
SPLIT = REPO_ROOT / "configs/exp/e1_split.json"
BANKS = ("collect_v1", "verif_r1", "verif_m5b")
SIG_NAMES = ("eo_x", "eo_y", "eo_z", "og_x", "og_y", "og_z", "obj_upz", "grip_open", "d_grip_obj",
             "finger_obj_contact", "obj_lift", "off_table")


def group(iid: str) -> str:
    return "__".join(iid.split("__")[:2])


def sigma(g: np.ndarray) -> np.ndarray:
    """g [..., >= 16] (GEOM_KEYS order, = first 16 dims of the CRIT-V sym vector) -> sigma [..., 12]."""
    g = np.asarray(g, np.float32)
    obj, goal, eef = g[..., 0:3], g[..., 3:6], g[..., 7:10]
    return np.concatenate([eef - obj, obj - goal, g[..., [IDX["obj_upz"], IDX["grip_open"], IDX["d_grip_obj"],
                                                          IDX["finger_obj_contact"], IDX["obj_lift"],
                                                          IDX["off_table"]]]], -1)


def end_index(valid: torch.Tensor) -> np.ndarray:
    """valid [K, F] -> index of the last valid latent / sym frame."""
    return valid.long().cumsum(1).argmax(1).numpy()


def wilson_lb(k: np.ndarray, n: np.ndarray, z: float = 1.0) -> np.ndarray:
    n = np.maximum(n, 1e-9)
    p = k / n
    den = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return np.clip((c - r) / den, 0, 1)


@dataclass
class Bank:
    task: np.ndarray          # [M] str
    grp: np.ndarray           # [M] str
    s0: np.ndarray            # [M, 12] start sigma
    s1: np.ndarray            # [M, 12] end sigma
    g0: np.ndarray            # [M, 16] start geometry (for gain calibration / retargeting)
    g1: np.ndarray            # [M, 16] end geometry
    succ: np.ndarray          # [M] bool, real pi continuation success
    actions: np.ndarray       # [M, 50, 7]
    q0: np.ndarray            # [M, 8] start proprio
    src: np.ndarray           # [M] str
    scale: np.ndarray         # [12] standardisation


def load_bank(exclude_groups: set[str] | None = None, cache: Path | None = None) -> Bank:
    """Every verified bridge of the train banks whose failure group is not excluded (default: the E1 held-out
    groups). 0 new sim: sym from data/critic3d, actions / success / valid from data/wm."""
    sp = json.loads(SPLIT.read_text())
    if exclude_groups is None:
        exclude_groups = set(sp["heldout_groups"]) if "heldout_groups" in sp else {group(i) for i in sp["heldout"]}
    if cache is not None and cache.exists():
        d = np.load(cache, allow_pickle=True)
        return Bank(**{k: d[k] for k in Bank.__dataclass_fields__})
    T, Gp, S0, S1, G0, G1, SU, A, Q0, SRC = [], [], [], [], [], [], [], [], [], []
    for b in BANKS:
        for fc in sorted(glob.glob(str(REPO_ROOT / "data/critic3d" / b / "*.pt"))):
            st = Path(fc).stem
            if group(st) in exclude_groups:
                continue
            fw = REPO_ROOT / "data/wm" / b / f"{st}.pt"
            if not fw.exists():
                continue
            w = torch.load(fw, weights_only=False, map_location="cpu")
            if isinstance(w["actions"], list) or w["actions"].shape[1] != 50 or "q" not in w:
                continue
            c = torch.load(fc, weights_only=False, map_location="cpu")
            sym = c["sym"].float().numpy()
            n = len(sym)
            lv = np.minimum(end_index(w["valid"]), sym.shape[1] - 1)
            g0, g1 = sym[:, 0, :16], sym[np.arange(n), lv, :16]
            T += [w["task"]] * n; Gp += [group(st)] * n
            G0.append(g0); G1.append(g1); S0.append(sigma(g0)); S1.append(sigma(g1))
            SU.append(c["success"].bool().numpy()); A.append(w["actions"].float().numpy())
            Q0.append(w["q"][:, 0].float().numpy()); SRC += list(w["source"])
    s1 = np.concatenate(S1)
    bank = Bank(np.array(T), np.array(Gp), np.concatenate(S0), s1, np.concatenate(G0), np.concatenate(G1),
                np.concatenate(SU), np.concatenate(A).astype(np.float32), np.concatenate(Q0), np.array(SRC),
                np.maximum(s1.std(0), 1e-3).astype(np.float32))
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **{k: getattr(bank, k) for k in Bank.__dataclass_fields__})
    log.info("bank: %d bridges, %d tasks, success %.3f, excluded %d groups", len(bank.succ),
             len(set(bank.task)), bank.succ.mean(), len(exclude_groups))
    return bank


class Competence:
    """c_hat(task, sigma) = Wilson LB of the real success of the k nearest bank END states (same task), times
    exp(-max(0, dbar / d0 - 1)). Torch on `dev` for speed (queries are imagined end states of many candidates)."""

    def __init__(self, bank: Bank, k: int = 32, z: float = 1.0, dev: str = "cpu"):
        self.k, self.z, self.dev = k, z, torch.device(dev)
        self.scale = torch.as_tensor(bank.scale, device=self.dev)
        self.by: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
        self.grp: dict[str, np.ndarray] = {}
        for t in sorted(set(bank.task)):
            m = bank.task == t
            x = torch.as_tensor(bank.s1[m], device=self.dev) / self.scale
            y = torch.as_tensor(bank.succ[m].astype(np.float32), device=self.dev)
            d = torch.cdist(x, x)
            d.fill_diagonal_(float("inf"))
            kk = min(k, len(x) - 1)
            d0 = float(d.topk(kk, largest=False).values.mean(1).median())
            self.by[t] = (x, y, d0)
            self.grp[t] = bank.grp[m]

    @torch.no_grad()
    def __call__(self, task: str, s: np.ndarray, return_parts: bool = False, exclude: str | None = None):
        """exclude: failure group whose bank nodes are ignored (leave-group-out when generating data for an
        instance whose own verified bridges are in the bank)."""
        if task not in self.by:
            out = np.zeros(len(s), np.float32)
            return (out, out, out) if return_parts else out
        x, y, d0 = self.by[task]
        q = torch.as_tensor(np.asarray(s, np.float32), device=self.dev) / self.scale
        D = torch.cdist(q, x)
        if exclude is not None:
            m = torch.as_tensor(self.grp[task] == exclude, device=self.dev)
            if m.any():
                D[:, m] = float("inf")
        kk = min(self.k, len(x) - int((self.grp[task] == exclude).sum()) if exclude is not None else len(x))
        dist, idx = D.topk(kk, largest=False)
        succ = y[idx].sum(1).cpu().numpy()
        lb = wilson_lb(succ, np.full(len(q), kk, np.float32), self.z)
        dbar = dist.mean(1).cpu().numpy()
        pess = np.exp(-np.maximum(0.0, dbar / d0 - 1.0))
        c = (lb * pess).astype(np.float32)
        return (c, lb.astype(np.float32), pess.astype(np.float32)) if return_parts else c


# ----------------------------------------------------------------------------------------------- routes


def calibrate_gain(bank: Bank, n: int = 4000, seed: int = 0) -> np.ndarray:
    """Least-squares metres-per-unit-action of the OSC position dims from bank bridges (eef displacement over the
    bridge vs summed action), per axis; robust to the early-terminated / blocked bridges by a median ratio."""
    rng = np.random.default_rng(seed)
    j = rng.choice(len(bank.succ), min(n, len(bank.succ)), replace=False)
    dpos = bank.g1[j, 7:10] - bank.g0[j, 7:10]
    s = bank.actions[j, :, :3].sum(1)
    out = []
    for ax in range(3):
        m = np.abs(s[:, ax]) > 5
        # least squares through the origin (median ratios are unstable when the summed action nearly cancels)
        out.append(float((dpos[m, ax] * s[m, ax]).sum() / (s[m, ax] ** 2).sum()) if m.sum() > 50 else 0.005)
    return np.clip(np.array(out, np.float32), 1e-3, 2e-2)


def _move(n: int, delta: np.ndarray, gain: np.ndarray, grip: float) -> np.ndarray:
    """n steps of constant OSC delta that moves the eef by `delta` metres (clipped to [-1, 1] per step)."""
    a = np.zeros((max(n, 0), 7), np.float32)
    if n <= 0:
        return a
    a[:, :3] = np.clip(delta / (gain * n), -1, 1)
    a[:, 6] = grip
    return a


def reach_route(eef: np.ndarray, obj: np.ndarray, anchor_g: np.ndarray, gain: np.ndarray, H: int = 50,
                lift: float = 0.06, fast: bool = False) -> np.ndarray:
    """Open-loop waypoint route from the current eef to the anchor's eef pose relative to the CURRENT object:
    open -> lift -> move above target -> descend -> (close -> lift if the anchor holds the object). [H, 7]."""
    target = obj + (anchor_g[7:10] - anchor_g[0:3])
    holds = anchor_g[IDX["grip_open"]] < 0.5 and anchor_g[IDX["finger_obj_contact"]] > 0.5
    n_open, n_close, n_post = 4, (8 if holds else 0), (8 if holds else 0)
    free = H - n_open - n_close - n_post
    n_up, n_xy, n_dn = (6, free - 12, 6) if fast else (8, free - 16, 8)
    up = np.array([0, 0, max(lift, target[2] + lift - eef[2])], np.float32)
    above = target + np.array([0, 0, lift], np.float32)
    p1 = eef + up
    segs = [_move(n_open, np.zeros(3), gain, -1.0), _move(n_up, up, gain, -1.0),
            _move(n_xy, above - p1, gain, -1.0), _move(n_dn, target - above, gain, -1.0)]
    if holds:
        segs += [_move(n_close, np.zeros(3), gain, 1.0),
                 _move(n_post, np.array([0, 0, max(0.02, anchor_g[IDX["obj_lift"]])], np.float32), gain, 1.0)]
    a = np.concatenate(segs)[:H]
    if len(a) < H:
        pad = np.zeros((H - len(a), 7), np.float32); pad[:, 6] = a[-1, 6]
        a = np.concatenate([a, pad])
    return a


def propose(bank: Bank, comp: Competence, task: str, g_f: np.ndarray, eef: np.ndarray, gain: np.ndarray,
            n_edges: int = 96, n_anchors: int = 48, seed: int = 0, exclude: str | None = None) -> dict:
    """Route candidates for one failure state (task, current geometry g_f [16], current eef [3]).
    Returns {actions [N, 50, 7], kind [N], prior [N] (graph score, no WM), anchor_c [N]}."""
    rng = np.random.default_rng(seed)
    m = np.nonzero((bank.task == task) & (bank.grp != (exclude if exclude is not None else "")))[0]
    sf = sigma(g_f)[None] / bank.scale
    comp_ = comp
    if len(m) == 0:  # no real node of this task outside the instance's own failure group -> ARG has nothing
        return {"actions": np.zeros((0, 50, 7), np.float32), "kind": np.array([], str),
                "prior": np.zeros(0, np.float32), "anchor_c": np.zeros(0, np.float32)}

    def comp(t, s):  # noqa: E306 (leave-group-out competence inside this proposal)
        return comp_(t, s, exclude=exclude)
    acts, kind, prior, ac = [], [], [], []
    # (i) recorded edges: bridges of this task that STARTED near sigma_f; prior = Wilson LB of the success of the
    # start-neighbourhood edges that end in the same end-node neighbourhood (here: the edge's own end competence
    # x its start similarity), so successful edges from similar starts rank first
    d0 = np.linalg.norm(bank.s0[m] / bank.scale - sf, axis=1)
    near = m[np.argsort(d0)[: 4 * n_edges]]
    c_end = comp(task, bank.s1[near])
    sim = np.exp(-np.linalg.norm(bank.s0[near] / bank.scale - sf, axis=1) / max(1e-3, float(np.median(d0))))
    sc = c_end * sim + 0.5 * bank.succ[near] * sim
    top = near[np.argsort(-sc)[:n_edges]]
    for j, s_ in zip(top, np.sort(-sc)[:n_edges]):
        acts.append(bank.actions[j]); kind.append("edge"); prior.append(float(-s_)); ac.append(float(comp(task, bank.s1[j:j + 1])[0]))
    # (ii) reach-to-anchor routes: anchors = high-competence real END states of this task (diverse by k-means on
    # sigma), instantiated in the current object frame
    ca = comp(task, bank.s1[m])
    cand = m[np.argsort(-ca)[: 8 * n_anchors]]
    x = bank.s1[cand] / bank.scale
    k = min(n_anchors, len(cand))
    cen = x[rng.choice(len(x), k, replace=False)]
    for _ in range(10):
        lab = ((x[:, None] - cen[None]) ** 2).sum(-1).argmin(1)
        for c in range(k):
            if (lab == c).any():
                cen[c] = x[lab == c].mean(0)
    ca_c = comp(task, bank.s1[cand])
    picks = []
    for c in range(k):
        mm = np.nonzero(lab == c)[0]
        if len(mm):
            picks.append(cand[mm[np.argmax(ca_c[mm])]])
    obj = g_f[0:3]
    for j in picks:
        c_j = float(comp(task, bank.s1[j:j + 1])[0])
        for fast in (False, True):
            acts.append(reach_route(eef, obj, bank.g1[j], gain, fast=fast)); kind.append("reach_fast" if fast else "reach")
            dist = np.linalg.norm((obj + bank.g1[j, 7:10] - bank.g1[j, 0:3]) - eef)
            prior.append(c_j * float(np.exp(-dist / 0.25))); ac.append(c_j)
    return {"actions": np.stack(acts).astype(np.float32), "kind": np.array(kind), "prior": np.array(prior, np.float32),
            "anchor_c": np.array(ac, np.float32)}
