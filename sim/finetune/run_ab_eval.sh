#!/usr/bin/env bash
# Closed-loop A/B evaluation on the 72 held-out episodes (finetune/build_heldout_eval_manifest.py) in twin v6flat_v3c
# (nominal appearance, no domain randomisation). Every policy gets the same inference path (policy_server.py: saved
# pre/post-processors, full 50-step chunks), the same seeds and the same layouts.
#   bash finetune/run_ab_eval.sh <run_name> <server host:port> <policy hub id | WSL pretrained_model dir> [extra eval args]
# The policy is passed to the eval script, which asks the server to load it (the eval script's own default would
# otherwise make the server load shilpitha-03/smolvla_sharpener_cube). The run fails if the server reports another policy.
set -u
# Env: EVAL_ROOT_WIN (Windows path of the eval folder), LEISAAC_WIN, LEISAAC_ENV_PS1 (see datagen/run_workers.sh).
: "${EVAL_ROOT_WIN:?set EVAL_ROOT_WIN}" "${LEISAAC_WIN:?set LEISAAC_WIN}" "${LEISAAC_ENV_PS1:?set LEISAAC_ENV_PS1}"
cd "$(dirname "$0")/.."
NAME=$1; SERVER=$2; POLICY=$3; shift 3
M=$EVAL_ROOT_WIN/heldout_eval_manifest.json
OUT=$EVAL_ROOT_WIN/$NAME
mkdir -p outputs/ab_eval_cf/logs
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command ". $LEISAAC_ENV_PS1; cd $LEISAAC_WIN; \$env:SO101_JOINTS='v3'; \$env:SO101_ACTUATOR='v3'; \$env:SO101_MAT='v2'; \$env:SO101_OBJECTS='v2b'; \$env:SO101_WRIST_CAMERA='v3c'; \$env:SO101_APPEARANCE='v2'; isaaclab -p scripts/evaluation/eval_manifest_sharpener_cube.py --manifest $M --out $OUT --max_seconds 60 --server $SERVER --policy $POLICY $*" \
  > outputs/ab_eval_cf/logs/eval_$NAME.log 2>&1 < /dev/null
rc=$?
got=$(grep -a "\[eval\] policy:" outputs/ab_eval_cf/logs/eval_$NAME.log | head -1)
case "$got" in *"'$POLICY'"*) ;; *) echo "[ab_eval] $NAME: POLICY MISMATCH: expected $POLICY, log says: $got"; exit 3;; esac
echo "[ab_eval] $NAME exit $rc $(date +%T)"
