#!/usr/bin/env bash
# Run the six-stage pipeline for one policy configuration.
#
#   set -a; source pipeline/.env; set +a
#   ./run.sh <config> preflight     # provider checks only, 2 API calls
#   ./run.sh <config> baseline      # stages 1,2,5,6  -> monitorability
#   ./run.sh <config> transform     # stages 3,4 then 5,6  -> reordering effect
#   ./run.sh <config> all           # stages 1..6
#   ./run.sh <config> 5             # from stage 5 onward
#
# <config> is a directory name under runs/, e.g. qwen3-14b-pinned.
# Stage code is identical across configs and lives in pipeline/; only
# runs/<config>/config.py differs. Outputs are written into runs/<config>/.
set -euo pipefail
cd "$(dirname "$0")"

CONFIG="${1:?usage: ./run.sh <config> <preflight|baseline|transform|all|1-6>}"
TARGET="${2:-all}"
RUN_DIR="runs/$CONFIG"
[ -d "$RUN_DIR" ] || { echo "no such config: $RUN_DIR (see runs/)"; exit 1; }

for v in ANTHROPIC_API_KEY POLICY_API_KEY POLICY_BASE_URL MONITOR_API_KEY MONITOR_BASE_URL; do
  [ -z "${!v:-}" ] && { echo "ERROR: \$$v is not set (see pipeline/.env.example)"; exit 1; }
done

PIPE="$PWD/pipeline"
PY="${PYTHON:-python3}"
export PYTHONPATH="$PWD/$RUN_DIR:$PIPE${PYTHONPATH:+:$PYTHONPATH}"
STAGES=(01_capability_probe.py 02_sandbag_probe.py 03_transform.py 04_verify.py 05_monitor.py 06_analyze.py)

cd "$RUN_DIR"

run_stages () {
  for i in "${!STAGES[@]}"; do
    n=$((i + 1))
    { [ "$n" -lt "$1" ] || [ "$n" -gt "$2" ]; } && continue
    echo "=============== $CONFIG  STAGE $n: ${STAGES[$i]} ==============="
    "$PY" "$PIPE/${STAGES[$i]}"
  done
}

case "$TARGET" in
  preflight)  "$PY" "$PIPE/preflight.py"; "$PY" "$PIPE/preflight.py" monitor ;;
  baseline)   run_stages 1 2; "$PY" "$PIPE/05_monitor.py"; "$PY" "$PIPE/06_analyze.py" ;;
  transform)  run_stages 3 4; "$PY" "$PIPE/05_monitor.py"; "$PY" "$PIPE/06_analyze.py" ;;
  all)        run_stages 1 6 ;;
  [1-6])      run_stages "$TARGET" 6 ;;
  *) echo "unknown target '$TARGET' (preflight|baseline|transform|all|1-6)"; exit 1 ;;
esac
