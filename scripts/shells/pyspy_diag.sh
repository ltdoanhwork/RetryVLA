#!/usr/bin/env bash
# py-spy dump of our diag_m0_windows process (read-only).
P=$(pgrep -f "scripts.lrs.diag_m0_windows" | head -1); echo PID=$P
/pfss/mlde/workspaces/mlde_wsp_IAS_SAMMerge/miniforge3/envs/retryvla/bin/py-spy dump --pid $P 2>&1 | head -40
