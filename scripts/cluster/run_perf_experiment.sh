#!/bin/bash
#SBATCH --job-name=ascy_perf
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=perf_exp_%j.out
#SBATCH --error=perf_exp_%j.err

# =====================================================
# ASCYLIB benchmark + hardware counters (perf stat)
#
# Same loop and same resume logic as run_full_experiment.sh, but every run is wrapped in
# `perf stat`, and the counters are added as columns to the CSV. The CSV can be uploaded
# to the analyzer as it is.
#
# Test first:   TEST_MODE=1 sbatch run_perf_experiment.sh
# Smaller grid: LIST_SIZES="1024" WORKLOADS="0" UPDATE_RATES="10 40 100" sbatch run_perf_experiment.sh
# Full grid:    sbatch run_perf_experiment.sh
# =====================================================

cd "$HOME/research/ASCYLIB-Cpp" || exit 1

# Load perf if it is provided as a module (ignored if it is already on PATH).
module load perf 2>/dev/null || true

ALGORITHMS=(${ALGORITHMS:-LL_LAZY LL_COUPLING LL_HARRIS_OPT LL_OPTIK_GL LL_OPTIK LL_PUGH})
LIST_SIZES=(${LIST_SIZES:-64 1024 8192})
THREAD_COUNTS=(${THREAD_COUNTS:-1 2 4 8 16 24 32})
WORKLOADS=(${WORKLOADS:-0 2})
UPDATE_RATES=(${UPDATE_RATES:-0 10 40 50 80 100})
REPETITIONS=${REPETITIONS:-3}
DURATION=${DURATION:-4000}

# Hardware events: cycles and instructions use fixed counters; the other four fit in the general
# counters of current Intel/AMD cores, so perf does not need to multiplex them.
# Software events (context switches, migrations, page faults) do not use hardware counters.
EVENTS=${EVENTS:-cycles,instructions,cache-references,cache-misses,branches,branch-misses,context-switches,cpu-migrations,page-faults}

if [[ "${TEST_MODE:-0}" == "1" ]]; then
    ALGORITHMS=(LL_LAZY LL_COUPLING)
    LIST_SIZES=(1024)
    THREAD_COUNTS=(1 4)
    WORKLOADS=(0)
    UPDATE_RATES=(10)
    REPETITIONS=1
    DURATION=1000
fi

RESULT_DIR="${RESULT_DIR:-results_perf_dataset}"
[[ "${TEST_MODE:-0}" == "1" ]] && RESULT_DIR="${RESULT_DIR}_test"
LOG_DIR="$RESULT_DIR/logs"
PERF_DIR="$RESULT_DIR/perf"
CSV_FILE="$RESULT_DIR/benchmark_results_perf.csv"
mkdir -p "$LOG_DIR" "$PERF_DIR"

exec 9>"$RESULT_DIR/.lock"
if ! flock -n 9; then
    echo "ERROR: Another experiment is already using $RESULT_DIR"
    exit 1
fi

if [[ ! -x bin/test_search ]]; then
    echo "ERROR: bin/test_search not found or not executable."
    exit 1
fi
if ! command -v perf > /dev/null; then
    echo "ERROR: perf not found on this compute node (try: module avail perf)."
    exit 1
fi

# Column name for each event, as the analyzer expects it (dashes become underscores).
EVENT_LIST=(${EVENTS//,/ })
COUNTER_COLS=$(printf ",%s" "${EVENT_LIST[@]//-/_}")

if [[ ! -s "$CSV_FILE" ]]; then
    echo "algorithm,initial_size,range,threads,workload,update_rate,rep,duration_ms,mops,job_id,node,exit_code${COUNTER_COLS},perf_min_running_percent,log_file" > "$CSV_FILE"
fi

# Resume: skip configurations already completed successfully.
declare -A DONE
while IFS=',' read -r algo size range threads workload update rep duration mops job node status rest; do
    [[ "$algo" == "algorithm" ]] && continue
    if [[ "$status" == "0" && -n "$mops" ]]; then
        DONE["$algo,$size,$threads,$workload,$update,$rep"]=1
    fi
done < "$CSV_FILE"

EXPECTED=$(( ${#ALGORITHMS[@]} * ${#LIST_SIZES[@]} * ${#THREAD_COUNTS[@]} * ${#WORKLOADS[@]} * ${#UPDATE_RATES[@]} * REPETITIONS ))
COMPLETED=${#DONE[@]}

echo "=============================================="
echo "ASCYLIB + PERF BENCHMARK"
echo "Job ID: $SLURM_JOB_ID   Node: $(hostname)   CPUs: $SLURM_CPUS_PER_TASK"
echo "perf: $(perf --version)   perf_event_paranoid: $(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null)"
echo "Events: $EVENTS"
echo "Expected runs: $EXPECTED   Already done: $COMPLETED   Results: $CSV_FILE"
echo "=============================================="
lscpu > "$RESULT_DIR/lscpu_$(hostname).txt" 2>/dev/null

for ALGO in "${ALGORITHMS[@]}"; do
for INITIAL_SIZE in "${LIST_SIZES[@]}"; do
    RANGE=$((2 * INITIAL_SIZE))
for WORKLOAD in "${WORKLOADS[@]}"; do
for UPDATE_RATE in "${UPDATE_RATES[@]}"; do
for THREADS in "${THREAD_COUNTS[@]}"; do
for REP in $(seq 1 "$REPETITIONS"); do
    KEY="$ALGO,$INITIAL_SIZE,$THREADS,$WORKLOAD,$UPDATE_RATE,$REP"
    [[ -n "${DONE[$KEY]:-}" ]] && continue

    TAG="${ALGO}_s${INITIAL_SIZE}_w${WORKLOAD}_u${UPDATE_RATE}_t${THREADS}_r${REP}"
    LOG_FILE="$LOG_DIR/$TAG.log"
    PERF_FILE="$PERF_DIR/$TAG.perf.csv"

    # perf runs inside the srun step, so it counts the benchmark on the same pinned cores.
    srun --ntasks=1 --cpus-per-task="$THREADS" --cpu-bind=cores \
        perf stat -x, -o "$PERF_FILE" -e "$EVENTS" \
        ./bin/test_search -a "$ALGO" -n "$THREADS" -i "$INITIAL_SIZE" -r "$RANGE" \
                          -u "$UPDATE_RATE" -w "$WORKLOAD" -d "$DURATION" \
        > "$LOG_FILE" 2>&1
    STATUS=$?

    MOPS=$(awk '$1=="#Mops" {print $2; exit}' "$LOG_FILE")

    # perf -x, line: value,unit,event,run_time,percent_running,... (event may end in :u)
    COUNTERS=""
    for EVENT in "${EVENT_LIST[@]}"; do
        VALUE=$(awk -F, -v e="$EVENT" '$3 ~ ("^" e "(:[a-zA-Z]+)?$") && $1 ~ /^[0-9.]+$/ {print $1; exit}' "$PERF_FILE" 2>/dev/null)
        COUNTERS="$COUNTERS,$VALUE"
    done
    # Lowest share of time any hardware event was actually counted (100 = no multiplexing).
    MINRUN=$(awk -F, '$1 ~ /^[0-9.]+$/ && $5 ~ /^[0-9.]+$/ {if (m=="" || $5<m) m=$5} END {print m}' "$PERF_FILE" 2>/dev/null)

    if [[ "$STATUS" -eq 0 && -n "$MOPS" ]]; then
        COMPLETED=$((COMPLETED + 1)); DONE["$KEY"]=1
        echo "[$COMPLETED/$EXPECTED] $TAG -> $MOPS Mops/s"
    else
        echo "FAILED $TAG (exit $STATUS): inspect $LOG_FILE and $PERF_FILE"
    fi

    echo "$ALGO,$INITIAL_SIZE,$RANGE,$THREADS,$WORKLOAD,$UPDATE_RATE,$REP,$DURATION,$MOPS,$SLURM_JOB_ID,$(hostname),$STATUS$COUNTERS,$MINRUN,$LOG_FILE" >> "$CSV_FILE"
done
done
done
done
done
done

echo "=============================================="
echo "Finished: $COMPLETED / $EXPECTED runs complete"
echo "CSV: $CSV_FILE   Raw perf output: $PERF_DIR   CPU details: $RESULT_DIR/lscpu_*.txt"
echo "=============================================="
