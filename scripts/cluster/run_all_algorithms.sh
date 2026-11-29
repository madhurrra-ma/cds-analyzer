#!/bin/bash
#SBATCH --job-name=ascy_all
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=all_algo_%j.out
#SBATCH --error=all_algo_%j.err

cd ~/research/ASCYLIB-Cpp || exit 1

# ---------------- CONFIGURATION ----------------

ALGORITHMS=(
    LL_LAZY
    LL_COUPLING
    LL_HARRIS_OPT
    LL_OPTIK_GL
    LL_OPTIK
    LL_PUGH
)

THREAD_COUNTS=(1 2 4 8 16 32)

REPETITIONS=3

DURATION=4000
INITIAL_SIZE=1024
RANGE=2048
UPDATE_RATE=1
WORKLOAD=2

# ---------------- OUTPUT SETUP ----------------

RESULT_DIR="results_skewed_${SLURM_JOB_ID}"
mkdir -p "$RESULT_DIR"

CSV_FILE="$RESULT_DIR/benchmark_results.csv"

echo "algorithm,threads,rep,workload,duration_ms,initial_size,range,update_rate,mops,transactions,job_id,node,exit_code" > "$CSV_FILE"

echo "======================================"
echo " ASCYLIB AUTOMATIC BENCHMARK"
echo "======================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "CPUs allocated: $SLURM_CPUS_PER_TASK"
echo "Output directory: $RESULT_DIR"

# ---------------- VALIDATION ----------------

if [ ! -x bin/test_search ]; then
    echo "ERROR: bin/test_search not found or not executable."
    exit 1
fi

# ---------------- BENCHMARK LOOP ----------------

TOTAL=0
SUCCESS=0
FAILED=0

for ALGO in "${ALGORITHMS[@]}"; do

    echo ""
    echo "######################################"
    echo " ALGORITHM: $ALGO"
    echo "######################################"

    for THREADS in "${THREAD_COUNTS[@]}"; do

        for REP in $(seq 1 "$REPETITIONS"); do

            TOTAL=$((TOTAL + 1))

            LOG_FILE="$RESULT_DIR/${ALGO}_t${THREADS}_r${REP}.log"

            echo ""
            echo "Running: $ALGO | Threads: $THREADS | Rep: $REP"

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
            TXS=$(awk '$1=="#txs" {gsub(/[()]/,"",$3); print $3; exit}' "$LOG_FILE")

            if [ "$STATUS" -eq 0 ] && [ -n "$MOPS" ]; then
                SUCCESS=$((SUCCESS + 1))
                echo "SUCCESS: $MOPS Mops/s"
            else
                FAILED=$((FAILED + 1))
                echo "FAILED: Check $LOG_FILE"
            fi

            echo "$ALGO,$THREADS,$REP,$WORKLOAD,$DURATION,$INITIAL_SIZE,$RANGE,$UPDATE_RATE,$MOPS,$TXS,$SLURM_JOB_ID,$(hostname),$STATUS" >> "$CSV_FILE"

        done
    done
done

# ---------------- FINAL SUMMARY ----------------

echo ""
echo "======================================"
echo " ALL EXPERIMENTS FINISHED"
echo "======================================"

echo "Total runs: $TOTAL"
echo "Successful: $SUCCESS"
echo "Failed: $FAILED"

echo "CSV dataset: $CSV_FILE"
echo "Raw logs: $RESULT_DIR/"

echo "======================================"


