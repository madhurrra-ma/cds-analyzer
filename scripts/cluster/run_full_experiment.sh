#!/bin/bash
#SBATCH --job-name=ascy_full
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=full_exp_%j.out
#SBATCH --error=full_exp_%j.err

cd "$HOME/research/ASCYLIB-Cpp" || exit 1

# =====================================================
# ASCYLIB COMPLETE BENCHMARK EXPERIMENT
# =====================================================

ALGORITHMS=(
    LL_LAZY
    LL_COUPLING
    LL_HARRIS_OPT
    LL_OPTIK_GL
    LL_OPTIK
    LL_PUGH
)

LIST_SIZES=(64 1024 8192)
THREAD_COUNTS=(1 2 4 8 16 24 32)
WORKLOADS=(0 2)
UPDATE_RATES=(0 10 40 50 80 100)

REPETITIONS=3
DURATION=4000

# Test mode: one small configuration only.
if [[ "${TEST_MODE:-0}" == "1" ]]; then
    ALGORITHMS=(LL_LAZY)
    LIST_SIZES=(64)
    THREAD_COUNTS=(1)
    WORKLOADS=(0)
    UPDATE_RATES=(0)
    REPETITIONS=1
fi

# Persistent directory: reused automatically on resubmission.
RESULT_DIR="${RESULT_DIR:-results_full_dataset}"
LOG_DIR="$RESULT_DIR/logs"
CSV_FILE="$RESULT_DIR/benchmark_results.csv"

mkdir -p "$LOG_DIR"

# Prevent two jobs from writing to the same dataset simultaneously.
exec 9>"$RESULT_DIR/.lock"
if ! flock -n 9; then
    echo "ERROR: Another experiment is already using $RESULT_DIR"
    exit 1
fi

if [[ ! -x bin/test_search ]]; then
    echo "ERROR: bin/test_search not found or not executable."
    exit 1
fi

# Initialize CSV if needed.
if [[ ! -s "$CSV_FILE" ]]; then
    echo "algorithm,initial_size,range,threads,workload,update_rate,rep,duration_ms,mops,job_id,node,exit_code,log_file" > "$CSV_FILE"
fi

# Load successful configurations from previous attempts.
declare -A DONE

while IFS=',' read -r algo size range threads workload update rep duration mops job node status log; do
    [[ "$algo" == "algorithm" ]] && continue

    if [[ "$status" == "0" && -n "$mops" ]]; then
        DONE["$algo,$size,$threads,$workload,$update,$rep"]=1
    fi
done < "$CSV_FILE"

# Calculate total expected configurations.
EXPECTED=$((
    ${#ALGORITHMS[@]} *
    ${#LIST_SIZES[@]} *
    ${#THREAD_COUNTS[@]} *
    ${#WORKLOADS[@]} *
    ${#UPDATE_RATES[@]} *
    REPETITIONS
))

COMPLETED=${#DONE[@]}
NEW_ATTEMPTS=0
NEW_SUCCESS=0
NEW_FAILED=0
SKIPPED=0

echo "=============================================="
echo "ASCYLIB MASTER BENCHMARK"
echo "=============================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "CPUs allocated: $SLURM_CPUS_PER_TASK"
echo "Expected configurations: $EXPECTED"
echo "Previously completed: $COMPLETED"
echo "Result directory: $RESULT_DIR"
echo "=============================================="

for ALGO in "${ALGORITHMS[@]}"; do
    for INITIAL_SIZE in "${LIST_SIZES[@]}"; do

        RANGE=$((2 * INITIAL_SIZE))

        for WORKLOAD in "${WORKLOADS[@]}"; do
            for UPDATE_RATE in "${UPDATE_RATES[@]}"; do
                for THREADS in "${THREAD_COUNTS[@]}"; do
                    for REP in $(seq 1 "$REPETITIONS"); do

                        KEY="$ALGO,$INITIAL_SIZE,$THREADS,$WORKLOAD,$UPDATE_RATE,$REP"

                        if [[ -n "${DONE[$KEY]:-}" ]]; then
                            SKIPPED=$((SKIPPED + 1))
                            continue
                        fi

                        NEW_ATTEMPTS=$((NEW_ATTEMPTS + 1))

                        ALGO_LOG_DIR="$LOG_DIR/$ALGO"
                        mkdir -p "$ALGO_LOG_DIR"

                        LOG_FILE="$ALGO_LOG_DIR/${ALGO}_s${INITIAL_SIZE}_w${WORKLOAD}_u${UPDATE_RATE}_t${THREADS}_r${REP}.log"

                        echo
                        echo "----------------------------------------------"
                        echo "Algorithm: $ALGO"
                        echo "Initial size: $INITIAL_SIZE"
                        echo "Range: $RANGE"
                        echo "Threads: $THREADS"
                        echo "Workload: $WORKLOAD"
                        echo "Update rate: $UPDATE_RATE%"
                        echo "Repetition: $REP"
                        echo "Progress: $COMPLETED / $EXPECTED"
                        echo "----------------------------------------------"

                        srun --ntasks=1 \
                             --cpus-per-task="$THREADS" \
                             --cpu-bind=cores \
                             ./bin/test_search \
                             -a "$ALGO" \
                             -n "$THREADS" \
                             -i "$INITIAL_SIZE" \
                             -r "$RANGE" \
                             -u "$UPDATE_RATE" \
                             -w "$WORKLOAD" \
                             -d "$DURATION" \
                             > "$LOG_FILE" 2>&1

                        STATUS=$?

                        MOPS=$(awk '$1=="#Mops" {print $2; exit}' "$LOG_FILE")

                        if [[ "$STATUS" -eq 0 && -n "$MOPS" ]]; then
                            NEW_SUCCESS=$((NEW_SUCCESS + 1))
                            COMPLETED=$((COMPLETED + 1))
                            DONE["$KEY"]=1
                            echo "SUCCESS: $MOPS Mops/s"
                        else
                            NEW_FAILED=$((NEW_FAILED + 1))
                            echo "FAILED: inspect $LOG_FILE"
                        fi

                        # Save immediately after every attempt.
                        echo "$ALGO,$INITIAL_SIZE,$RANGE,$THREADS,$WORKLOAD,$UPDATE_RATE,$REP,$DURATION,$MOPS,$SLURM_JOB_ID,$(hostname),$STATUS,$LOG_FILE" >> "$CSV_FILE"

                        echo "Overall progress: $COMPLETED / $EXPECTED"

                    done
                done
            done
        done
    done
done

echo
echo "=============================================="
echo "EXPERIMENT JOB FINISHED"
echo "=============================================="
echo "Expected configurations: $EXPECTED"
echo "Completed configurations: $COMPLETED"
echo "Remaining configurations: $((EXPECTED - COMPLETED))"
echo "New attempts: $NEW_ATTEMPTS"
echo "New successes: $NEW_SUCCESS"
echo "New failures: $NEW_FAILED"
echo "Skipped previously completed: $SKIPPED"
echo "CSV: $CSV_FILE"
echo "Logs: $LOG_DIR"
echo "=============================================="
