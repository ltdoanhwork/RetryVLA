#!/usr/bin/env bash
# 2026-12-04: re-fetch the HF assets the pi0 Goal track needs (the shared HF hub cache was wiped ~2026-11-27):
# lerobot/pi0_base (14 GB), google/paligemma-3b-pt-224 tokenizer files only, yifengzhu-hf/LIBERO-datasets libero_goal/* (6.4 GB).
cd /pfss/mlde/workspaces/mlde_wsp_IAS_SAMMerge/RetryVLA; source env/activate.sh >/dev/null 2>&1
unset HF_HUB_OFFLINE; export HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0
python - <<'EOF'
import time
from huggingface_hub import snapshot_download
jobs = [("google/paligemma-3b-pt-224", "model", ["tokenizer*", "special_tokens_map.json", "added_tokens.json"]),
        ("lerobot/pi0_base", "model", None),
        ("yifengzhu-hf/LIBERO-datasets", "dataset", ["libero_goal/*"])]
for r, t, pat in jobs:
    for k in range(6):
        try:
            p = snapshot_download(r, repo_type=t, allow_patterns=pat, max_workers=4)
            print("OK", r, p, flush=True); break
        except Exception as e:
            print("retry", r, k, type(e).__name__, str(e)[:200], flush=True); time.sleep(60)
EOF
echo DL_DONE
