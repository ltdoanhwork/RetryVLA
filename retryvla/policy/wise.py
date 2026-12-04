"""X1 (SOLUTIONS_TRAINING_2026-11-27 section 4): WiSE-FT / model-soup interpolation of pi0 Goal checkpoints.

All Goal runs are M0 (merged) + one fresh LoRA + full update of SigLIP / projections, so after `load_policy` (which
MERGES every LoRA into the base weights: W = W0 + B A) a linear interpolation of the merged parameters is exactly
theta(alpha) = W0 + sum_i w_i B_i A_i for the LoRA layers and a plain linear interpolation for the fully trained
modules. This equals the rank-concat LoRA of the doc (3.A) without writing a merged checkpoint to /pfss (quota): the
mixture is built in GPU memory at eval time.

mix spec (CLI `--mix`): "ckptB:wB,ckptC:wC,..."; the base `--ckpt` gets weight 1 - sum(w). Normaliser / processor
stats are taken from `--ckpt` (bit-identical across all Goal runs: DEBUG_2026-11-27_LRS section 1).
"""

from __future__ import annotations

import torch


def parse_mix(spec: str | None) -> list[tuple[str, float]]:
    if not spec:
        return []
    out = []
    for part in spec.split(","):
        c, w = part.rsplit(":", 1)
        out.append((c, float(w)))
    return out


@torch.no_grad()
def apply_mix(wrapper, mix: list[tuple[str, float]], res: int = 128, n_action_steps: int = 5) -> dict:
    """In place: wrapper.policy <- (1 - sum w) * wrapper.policy + sum w_i * policy(ckpt_i). fp32 accumulation."""
    from retryvla.policy import pi0_lora as P

    if not mix:
        return {}
    w0 = 1.0 - sum(w for _, w in mix)
    tgt = wrapper.policy
    sd = {k: v for k, v in tgt.state_dict().items()}
    acc = {k: v.float() * w0 for k, v in sd.items() if v.is_floating_point()}
    n_diff = {}
    for c, w in mix:
        other, _, _ = P.load_policy(c, res=res, n_action_steps=n_action_steps, device=str(wrapper.device))
        osd = other.state_dict()
        assert set(osd) == set(sd), f"state-dict keys differ for {c}"
        nd = 0
        for k in acc:
            ov = osd[k].float()
            nd += int(not torch.equal(ov, sd[k].float()))
            acc[k].add_(ov, alpha=w)
        n_diff[c] = nd
        del other, osd
        torch.cuda.empty_cache()
    for k, v in acc.items():
        sd[k].copy_(v.to(sd[k].dtype))
    del acc
    torch.cuda.empty_cache()
    info = {"base": wrapper.path, "w_base": w0, "mix": mix, "tensors_differing_from_base": n_diff}
    print("[wise] applied", info, flush=True)
    return info
