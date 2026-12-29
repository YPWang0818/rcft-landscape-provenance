#!/usr/bin/env bash
# One entry of the full verification run of Part III as an independent process: one stage of one candidate (or "all": the
# complete verification with every statement), under nice and ulimit -v, with its own log and status files.  Any entry can be
# started, stopped and started again by itself, while others run; it resumes from the work units on disk (doc/exotic.md, "Full
# verification run").  scripts/exotic-full-run.sh starts its queue through this script.
#
#   scripts/exotic-run-one.sh CANDIDATE STAGE|all [--mem-gb G] [--nice N] [--threads T] [--python PY] [--state DIR]
#                                                 [--suffix S] [--background]
#
#   --mem-gb G     ulimit -v of the process in GiB (default 24)
#   --nice N       nice level (default 10)
#   --threads T    OMP/OPENBLAS/MKL threads unless already set (default 1)
#   --python PY    interpreter (default: $PYTHON, else .venv/bin/python of the repository, else python3)
#   --state DIR    logs and status files (default logs/exotic/run)
#   --suffix S     the log is <CANDIDATE>_<STAGE>.S.log (several processes of a stage whose units are independent)
#   --background   detach (setsid, nohup) and print the process id and the log
#
# Log: <state>/<CANDIDATE>_<STAGE>.log.  Status: <state>/status/<CANDIDATE>_<STAGE>.done (the stage's result exists and, for
# "all", every statement is confirmed) or .failed (exit status and time).  Exit status: that of the computation; 75 when the
# stage, or a work unit it needs, is being computed by another process (nothing is recorded; start it again later); 143 when
# stopped by a signal (nothing is recorded).
set -u -o pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
[ $# -ge 2 ] || { sed -n '2,23p' "$0"; exit 2; }
CAND="$1"; STAGE="$2"; shift 2
MEM_GB=24; NICE=10; THREADS=1; PY="${PYTHON:-}"; RUN=logs/exotic/run; SUFFIX=""; BG=0
ARGS=("$@")
while [ $# -gt 0 ]; do
    case "$1" in
        --mem-gb) MEM_GB="$2"; shift 2 ;;
        --nice) NICE="$2"; shift 2 ;;
        --threads) THREADS="$2"; shift 2 ;;
        --python) PY="$2"; shift 2 ;;
        --state) RUN="$2"; shift 2 ;;
        --suffix) SUFFIX=".$2"; shift 2 ;;
        --background) BG=1; shift ;;
        -h|--help) sed -n '2,23p' "$0"; exit 0 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
case "$STAGE" in *,*) echo "one stage per entry: $STAGE" >&2; exit 2 ;; esac
if [ -z "$PY" ]; then
    if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
fi
ID="${CAND}_${STAGE}"
STATUS="$RUN/status"
LOG="$RUN/$ID$SUFFIX.log"
mkdir -p "$STATUS"

if [ "$BG" = 1 ]; then
    FWD=()
    for a in ${ARGS[@]+"${ARGS[@]}"}; do [ "$a" = --background ] || FWD+=("$a"); done
    setsid nohup "$0" "$CAND" "$STAGE" ${FWD[@]+"${FWD[@]}"} > /dev/null 2>&1 < /dev/null &
    echo "started $ID (pid $!), log $LOG"
    exit 0
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$THREADS}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-$THREADS}" \
       MKL_NUM_THREADS="${MKL_NUM_THREADS:-$THREADS}" PYTHONUNBUFFERED=1

CHILD=""
stop() { [ -n "$CHILD" ] && kill "$CHILD" 2>/dev/null; echo "=== $(date '+%F %T') stopped $ID (signal)" >> "$LOG"; exit 143; }
trap stop INT TERM

t0=$(date +%s)
{
    echo "=== $(date '+%F %T') start $ID (pid $$, ulimit -v $MEM_GB GiB, $(hostname))"
    if [ "$STAGE" = all ]; then
        ( ulimit -v $((MEM_GB * 1024 * 1024)); exec nice -n "$NICE" "$PY" -m voaclass.exotic "$CAND" --mode full \
            --json "$RUN/$CAND-statements.json" ) &
    else
        ( ulimit -v $((MEM_GB * 1024 * 1024)); exec nice -n "$NICE" "$PY" -m voaclass.exotic "$CAND" --mode full --stages "$STAGE" ) &
    fi
    CHILD=$!
    wait $CHILD
    rc=$?
    echo "=== $(date '+%F %T') end $ID: exit $rc after $(( $(date +%s) - t0 )) s"
} >> "$LOG" 2>&1
if [ $rc -eq 0 ]; then
    rm -f "$STATUS/$ID.failed"
    date '+%F %T' > "$STATUS/$ID.done"
elif [ $rc -ne 75 ] && [ ! -f "$STATUS/$ID.done" ]; then
    echo "exit $rc $(date '+%F %T') ($LOG)" > "$STATUS/$ID.failed"
fi
exit $rc
