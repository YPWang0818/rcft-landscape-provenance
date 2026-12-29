#!/usr/bin/env bash
# The full verification run of Part III (python -m voaclass.exotic N --mode full), for a server: a queue of independent
# entries, one stage each, started through scripts/exotic-run-one.sh, JOBS processes at a time, each under nice and its own
# ulimit -v, with its own log and status.  An entry that fails stops nothing else; it is retried (up to --attempts) and can be
# started again by hand at any time, also while the driver runs (doc/exotic.md, "Full verification run").
#
#   scripts/exotic-full-run.sh [--queue FILE] [--jobs N] [--mem-gb G] [--total-mem-gb G] [--nice N] [--threads T]
#                              [--attempts K] [--python PY] [--state DIR] [--only CANDIDATE[_STAGE],...] [--dry-run] [--plan]
#
#   --queue FILE   queue lines "CANDIDATE STAGE [mem=G] [procs=N] [after=STAGE,...]" or "CANDIDATE all"; '#' starts a comment.
#                  mem: the ulimit -v of the entry in GiB (default --mem-gb); procs: processes started for the entry (a stage
#                  whose work units are independent: they share the units); after: the entry waits until these stages of the
#                  same candidate are done (stages that compute the same work units).  "all": the complete verification with
#                  every statement, after all other entries of the candidate.  Default: scripts/exotic-full-queue.txt
#   --jobs N       processes at a time (default 2)
#   --mem-gb G     default ulimit -v of a process in GiB (default 24)
#   --total-mem-gb G   the limits of the processes running at a time add up to at most G GiB (default 0: no bound).  For a
#                  machine or an account with a memory cap: a process is started only while its limit fits, so that a process
#                  that outgrows its own limit fails by itself (MemoryError) and the kernel never kills another one.  An entry
#                  with mem above G runs alone, with the limit G
#   --nice N       nice level (default 10)
#   --threads T    OMP/OPENBLAS/MKL threads per process unless already set (default 1)
#   --attempts K   give up an entry after K failed attempts over all invocations (default 3; status/<entry>.attempts)
#   --python PY    interpreter (default: $PYTHON, else .venv/bin/python of the repository, else python3)
#   --state DIR    the directory of the logs and status files (default logs/exotic/run)
#   --only LIST    only these entries (CANDIDATE: all its entries; CANDIDATE_STAGE: one)
#   --dry-run      print what would run (and what is done) and exit
#   --plan         print the work units of every candidate of the queue (--mode full --plan) and exit
#
# State: logs/exotic/run/: <CANDIDATE>_<STAGE>.log, driver.log, status/<entry>.done | .failed | .attempts | .running.<k>,
# driver.lock.  An entry is done when its stage's result exists: an entry whose result is already on disk is marked done in
# seconds, so the status files can be deleted at any time.  Run the driver again after an interruption (or let the systemd unit
# of scripts/install-exotic-full-run-unit.sh do it).  To recompute a stage, delete its result and unit directory in
# logs/exotic/<candidate>/.  Exit status 0 when the queue is worked off (every entry done or out of attempts: see driver.log),
# 130 on a signal.
set -u -o pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

QUEUE="scripts/exotic-full-queue.txt"
JOBS=2
MEM_GB=24
TOTAL_GB=0
NICE=10
THREADS=1
ATTEMPTS=3
PY="${PYTHON:-}"
DRY=0
PLAN=0
ONLY=""
RUN=logs/exotic/run
while [ $# -gt 0 ]; do
    case "$1" in
        --queue) QUEUE="$2"; shift 2 ;;
        --jobs) JOBS="$2"; shift 2 ;;
        --mem-gb) MEM_GB="$2"; shift 2 ;;
        --total-mem-gb) TOTAL_GB="$2"; shift 2 ;;
        --nice) NICE="$2"; shift 2 ;;
        --threads) THREADS="$2"; shift 2 ;;
        --attempts) ATTEMPTS="$2"; shift 2 ;;
        --python) PY="$2"; shift 2 ;;
        --state) RUN="$2"; shift 2 ;;
        --only) ONLY="$2"; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        --plan) PLAN=1; shift ;;
        -h|--help) sed -n '2,35p' "$0"; exit 0 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
if [ -z "$PY" ]; then
    if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
fi
[ -f "$QUEUE" ] || { echo "no queue file $QUEUE" >&2; exit 2; }
[ -n "$RUN" ] || { echo "empty --state" >&2; exit 2; }

STATUS="$RUN/status"
say() { echo "$(date '+%F %T') $*" | tee -a "$RUN/driver.log"; }

# the queue: parallel arrays in file order
IDS=(); CANDS=(); STAGES=(); MEMS=(); PROCS=(); AFTERS=()
selected() {
    [ -z "$ONLY" ] && return 0
    local x
    for x in ${ONLY//,/ }; do
        if [ "$x" = "$1" ] || [ "$x" = "$1_$2" ]; then return 0; fi
    done
    return 1
}
while read -r cand stage rest; do
    case "$cand" in ''|'#'*) continue ;; esac
    [ -n "$stage" ] || { echo "queue line without a stage: $cand" >&2; exit 2; }
    case "$stage" in *,*) echo "one stage per queue line: $cand $stage" >&2; exit 2 ;; esac
    selected "$cand" "$stage" || continue
    mem="$MEM_GB"; procs=1; after=""
    for opt in $rest; do
        case "$opt" in
            '#'*) break ;;
            mem=*) mem="${opt#mem=}" ;;
            procs=*) procs="${opt#procs=}" ;;
            after=*) after="${opt#after=}" ;;
            *) echo "unknown option '$opt' in the queue line: $cand $stage" >&2; exit 2 ;;
        esac
    done
    if [ "$TOTAL_GB" -gt 0 ] && [ "$mem" -gt "$TOTAL_GB" ]; then mem="$TOTAL_GB"; fi
    IDS+=("${cand}_${stage}"); CANDS+=("$cand"); STAGES+=("$stage"); MEMS+=("$mem"); PROCS+=("$procs"); AFTERS+=("$after")
done < "$QUEUE"
N=${#IDS[@]}

attempts() { if [ -f "$STATUS/$1.attempts" ]; then cat "$STATUS/$1.attempts"; else echo 0; fi; }
is_done() { [ -f "$STATUS/$1.done" ]; }
running() { find "$STATUS" -maxdepth 1 -name "$1.running.*" 2>/dev/null | wc -l; }
all_running() { find "$STATUS" -maxdepth 1 -name '*.running.*' 2>/dev/null | wc -l; }
mem_running() {                                     # the limits of the running processes, added up (GiB)
    local j t=0
    for ((j = 0; j < N; j++)); do t=$(( t + $(running "${IDS[$j]}") * ${MEMS[$j]} )); done
    echo "$t"
}
room() {                                            # how many more processes of entry $1 fit under --total-mem-gb
    if [ "$TOTAL_GB" -le 0 ]; then echo 1000000; else echo $(( (TOTAL_GB - $(mem_running)) / ${MEMS[$1]} )); fi
}
clear_running() { find "$STATUS" -maxdepth 1 \( -name '*.running.*' -o -name '*.pid' -o -name '*.busy' \) -delete 2>/dev/null; }
ready() {                                           # the entries this one waits for are done
    local i="$1" j s
    if [ "${STAGES[$i]}" = all ]; then
        for ((j = 0; j < N; j++)); do
            if [ "${CANDS[$j]}" = "${CANDS[$i]}" ] && [ "$j" != "$i" ] && ! is_done "${IDS[$j]}"; then return 1; fi
        done
        return 0
    fi
    for s in ${AFTERS[$i]//,/ }; do is_done "${CANDS[$i]}_$s" || return 1; done
    return 0
}

if [ "$PLAN" = 1 ]; then
    for c in $(printf '%s\n' "${CANDS[@]}" | awk '!seen[$0]++'); do
        "$PY" -m voaclass.exotic "$c" --mode full --plan
    done
    exit 0
fi

if [ "$DRY" = 1 ]; then
    echo "repository $REPO; python $PY; jobs $JOBS; default ulimit -v $MEM_GB GiB; total $TOTAL_GB GiB; nice $NICE; threads $THREADS"
    for ((i = 0; i < N; i++)); do
        id="${IDS[$i]}"; n=$(attempts "$id")
        if is_done "$id"; then st="done"; elif [ "$n" -ge "$ATTEMPTS" ]; then st="gave up ($n failures)"
        elif [ -f "$STATUS/$id.failed" ]; then st="failed $n x (retried)"; elif ready "$i"; then st="to run"; else st="waits"; fi
        printf '%-28s %-22s mem %3s GiB  procs %s  %s\n' "$id" "[$st]" "${MEMS[$i]}" "${PROCS[$i]}" \
            "$([ -n "${AFTERS[$i]}" ] && echo "after ${AFTERS[$i]}")"
    done
    exit 0
fi

mkdir -p "$STATUS"
exec 9>"$RUN/driver.lock"
flock -n 9 || { echo "another exotic-full-run.sh holds $RUN/driver.lock" >&2; exit 1; }
clear_running                                       # markers of an interrupted run (the lock says no driver is running)

cleanup() {
    local p
    for p in $(jobs -p); do kill "$p" 2>/dev/null; done
    wait
    clear_running
    say "driver stopped (signal)"
    exit 130
}
trap cleanup INT TERM

declare -A OPEN=() BUSY=() NEXT=()
start() {                                           # one process of entry $1, number $2
    local i="$1" k="$2" id="${IDS[$1]}" sfx=()
    [ "${PROCS[$i]}" -gt 1 ] && sfx=(--suffix "p$k")
    : > "$STATUS/$id.running.$k"
    (
        trap 'kill $child 2>/dev/null' TERM INT
        scripts/exotic-run-one.sh "${CANDS[$i]}" "${STAGES[$i]}" --mem-gb "${MEMS[$i]}" --nice "$NICE" --threads "$THREADS" \
            --python "$PY" --state "$RUN" ${sfx[@]+"${sfx[@]}"} &
        child=$!
        wait $child
        rc=$?
        [ $rc -eq 75 ] && : > "$STATUS/$id.busy"
        find "$STATUS" -maxdepth 1 -name "$id.running.$k" -delete
        exit $rc
    ) 9>&- &
}
settle() {                                          # close the attempts of the entries whose processes have all ended
    local id
    for id in "${!OPEN[@]}"; do
        [ "$(running "$id")" -gt 0 ] && continue
        unset "OPEN[$id]"
        if is_done "$id"; then
            say "done $id"
        elif [ -f "$STATUS/$id.busy" ]; then
            BUSY[$id]=1                                 # held by another process: no attempt counted, tried again later
            say "busy $id (the stage or one of its units is held by another process)"
        else
            echo $(( $(attempts "$id") + 1 )) > "$STATUS/$id.attempts"
            say "FAILED $id (attempt $(attempts "$id") of $ATTEMPTS; see $RUN/$id*.log)"
        fi
        find "$STATUS" -maxdepth 1 -name "$id.busy" -delete
    done
}
launchable() {                                      # entry $1 could be started now (slots aside)
    local id="${IDS[$1]}"
    is_done "$id" && return 1
    [ -n "${OPEN[$id]+x}" ] && return 1
    [ "$(attempts "$id")" -lt "$ATTEMPTS" ] || return 1
    ready "$1"
}

say "driver start: $N entries, jobs $JOBS, default ulimit -v $MEM_GB GiB, total $TOTAL_GB GiB, nice $NICE, python $PY"
while :; do
    settle
    for ((i = 0; i < N; i++)); do
        id="${IDS[$i]}"
        free=$(( JOBS - $(all_running) ))
        [ "$free" -le 0 ] && break
        launchable "$i" || continue
        [ -n "${BUSY[$id]+x}" ] && continue
        n="${PROCS[$i]}"; [ "$n" -gt "$free" ] && n="$free"
        fit=$(room "$i"); [ "$n" -gt "$fit" ] && n="$fit"
        [ "$n" -le 0 ] && continue                      # its limit does not fit now: a smaller entry further down may
        say "start $id ($n process$([ "$n" -gt 1 ] && echo es), ulimit -v ${MEMS[$i]} GiB)"
        OPEN[$id]=1
        for ((k = 1; k <= n; k++)); do start "$i" "$k"; done
        NEXT[$id]=$((n + 1))
    done
    for ((i = 0; i < N; i++)); do                       # free slots: more processes for the running entries with procs > 1
        id="${IDS[$i]}"
        [ -n "${OPEN[$id]+x}" ] || continue
        r=$(running "$id")
        while [ "$r" -gt 0 ] && [ "$r" -lt "${PROCS[$i]}" ] && [ "$(all_running)" -lt "$JOBS" ] && [ "$(room "$i")" -ge 1 ] \
                && ! is_done "$id"; do
            say "start $id (one more process)"
            start "$i" "${NEXT[$id]}"
            NEXT[$id]=$(( ${NEXT[$id]} + 1 )); r=$((r + 1))
        done
    done
    if [ "$(all_running)" -gt 0 ]; then
        wait -n 2>/dev/null
        BUSY=()                                         # something ended: the entries held elsewhere may be free now
        continue
    fi
    settle
    [ "${#OPEN[@]}" -eq 0 ] || continue
    more=0
    for ((i = 0; i < N; i++)); do launchable "$i" && more=1; done
    [ $more = 1 ] || break
    if [ "${#BUSY[@]}" -gt 0 ]; then                    # only entries held by processes outside this driver: look again later
        BUSY=()
        sleep "${EXOTIC_BUSY_WAIT:-300}"
    fi
done
done_n=0; open_n=0
for ((i = 0; i < N; i++)); do
    if is_done "${IDS[$i]}"; then done_n=$((done_n + 1)); else open_n=$((open_n + 1)); say "open: ${IDS[$i]}"; fi
done
say "driver end: $done_n of $N entries done, $open_n open (failed, or waiting for a failed one: see $RUN/<entry>.log)"
exit 0
