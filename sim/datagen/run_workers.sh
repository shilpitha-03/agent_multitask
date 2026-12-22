#!/usr/bin/env bash
# Supervisor for headless counterfactual generation workers (Isaac on Windows, driven from WSL).
# Env: CF_ROOT (WSL path of the output root), CF_ROOT_WIN (same folder as Windows sees it), LEISAAC_WIN (Windows path of
# the LeIsaac checkout with sim/isaac copied in), LEISAAC_ENV_PS1 (PowerShell script that puts isaaclab on PATH), TWIN.
#   run_workers.sh <worker_name> <slot> [<slot> ...]
# Runs the Isaac generator on the slots not yet filled (logs/slots.jsonl). If the worker log is silent for
# STALL_MIN minutes the worker's own Windows PID (logs/worker_<name>.pid) is killed; up to MAX_RESTARTS restarts.
# An interrupted group's partial shard is moved to rejected/<gid>_unfinished_* by the generator and redone.
set -u
ROOT=${CF_ROOT:?set CF_ROOT}; WROOT=${CF_ROOT_WIN:?set CF_ROOT_WIN}; TWIN=${TWIN:-v6flat_v3c}
: "${LEISAAC_WIN:?set LEISAAC_WIN}" "${LEISAAC_ENV_PS1:?set LEISAAC_ENV_PS1}"
NAME=$1; shift
STALL_MIN=${STALL_MIN:-12}; MAX_RESTARTS=${MAX_RESTARTS:-3}
mkdir -p "$ROOT/logs"
for try in $(seq 0 "$MAX_RESTARTS"); do
  [ -f "$ROOT/STOP" ] && { echo "[sup $NAME] STOP present"; exit 0; }
  todo=()
  for s in "$@"; do
    gid=$(grep -oE "\"slot\": \"$s\", \"gid\": \"[A-Z][A-Za-z0-9-]*\"" "$ROOT/logs/slots.jsonl" 2>/dev/null | tail -1 | grep -oE "[A-Z][A-Za-z0-9-]*\"$" | tr -d '"')
    { [ -n "$gid" ] && [ -f "$ROOT/diagnostics/$gid/group_done.json" ]; } || todo+=("$s")
  done
  [ ${#todo[@]} -eq 0 ] && { echo "[sup $NAME] all slots filled"; exit 0; }
  LOG="$ROOT/logs/worker_${NAME}_try${try}.log"
  echo "[sup $NAME $(date +%H:%M:%S)] try $try: slots ${todo[*]} -> $LOG"
  rm -f "$ROOT/logs/worker_${NAME}.pid"
  powershell.exe -NoProfile -ExecutionPolicy Bypass -Command ". $LEISAAC_ENV_PS1; cd $LEISAAC_WIN; isaaclab -p scripts/datagen/generate_sharpener_cube_cf.py --twin $TWIN --manifest ${MANIFEST:-$WROOT/manifest/groups_manifest.json} --out $WROOT --worker $NAME --slots ${todo[*]}" > "$LOG" 2>&1 < /dev/null &
  ppid=$!
  while kill -0 $ppid 2>/dev/null; do
    sleep 30
    age=$(( $(date +%s) - $(stat -c %Y "$LOG") ))
    if grep -q "\] exit$" "$LOG" && [ $age -gt 60 ]; then  # python finished; the PowerShell wrapper sometimes lingers
      kill $ppid 2>/dev/null; break
    fi
    if [ $age -gt $(( STALL_MIN * 60 )) ]; then
      wpid=$(cat "$ROOT/logs/worker_${NAME}.pid" 2>/dev/null)
      echo "[sup $NAME $(date +%H:%M:%S)] log silent ${age}s: killing worker PID ${wpid:-?}"
      [ -n "$wpid" ] && taskkill.exe /PID "$wpid" /F
      sleep 10; kill $ppid 2>/dev/null
      break
    fi
  done
  wait $ppid 2>/dev/null
  echo "[sup $NAME $(date +%H:%M:%S)] worker exited: $(grep -E '\] exit|Traceback' "$LOG" | tail -1)"
done
echo "[sup $NAME] restart budget exhausted"
