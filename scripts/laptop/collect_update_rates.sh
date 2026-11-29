#!/bin/bash

# ============================================================
# ASCYLIB Update-Rate Experiment
# LL_HARRIS_OPT | 1024 elements | Uniform workload
#
# Update rates: 1%, 10%, 80%, 100%
# Threads: 1, 2, 4, 8, 12, 16, 18
# Repetitions: 3
# Duration: 4000 ms
# ============================================================

ALGO="$1"

if [ -z "$ALGO" ]; then
    echo "Usage: ./collect_update_rates.sh ALGORITHM"
    exit 1
fi
INITIAL=1024
RANGE=2048
WORKLOAD=0
DURATION=4000
REPS=3

THREAD_LIST=(1 2 4 8 12 16 18)
UPDATE_LIST=(1 10 80 100)

OUTPUT="scalability_${ALGO}_i1024_update_rates.csv"

# CSV header
echo "algorithm,threads,list_size,range,update_rate,workload,run,throughput_mops,cycles,instructions,cache_references,cache_misses,branches,branch_misses,context_switches,cpu_migrations" > "$OUTPUT"

for UPDATE in "${UPDATE_LIST[@]}"
do
    for THREADS in "${THREAD_LIST[@]}"
    do
        for ((run=1; run<=REPS; run++))
        do
            echo ""
            echo "============================================================"
            echo "Algorithm : $ALGO"
            echo "Threads   : $THREADS"
            echo "Size      : $INITIAL"
            echo "Range     : $RANGE"
            echo "Update    : $UPDATE%"
            echo "Workload  : Uniform"
            echo "Run       : $run / $REPS"
            echo "============================================================"

            PERF_OUT=$(mktemp)
            RUN_OUTPUT=$(mktemp)

            perf stat \
                -o "$PERF_OUT" \
                -e cycles,instructions,cache-references,cache-misses,branches,branch-misses,context-switches,cpu-migrations \
                ./bin/test_search \
                -a "$ALGO" \
                -n "$THREADS" \
                -i "$INITIAL" \
                -r "$RANGE" \
                -u "$UPDATE" \
                -w "$WORKLOAD" \
                -d "$DURATION" \
                > "$RUN_OUTPUT" 2>&1

            cat "$RUN_OUTPUT"

            # Extract throughput
            THROUGHPUT=$(grep "#Mops" "$RUN_OUTPUT" | tail -1 | awk '{print $2}')

            # Extract performance counters
            CYCLES=$(grep "cycles:u" "$PERF_OUT" | awk '{print $1}')
            INSTRUCTIONS=$(grep "instructions:u" "$PERF_OUT" | awk '{print $1}')
            CACHE_REFERENCES=$(grep "cache-references:u" "$PERF_OUT" | awk '{print $1}')
            CACHE_MISSES=$(grep "cache-misses:u" "$PERF_OUT" | awk '{print $1}')
            BRANCHES=$(grep "branches:u" "$PERF_OUT" | awk '{print $1}')
            BRANCH_MISSES=$(grep "branch-misses:u" "$PERF_OUT" | awk '{print $1}')
            CONTEXT_SWITCHES=$(grep "context-switches:u" "$PERF_OUT" | awk '{print $1}')
            CPU_MIGRATIONS=$(grep "cpu-migrations:u" "$PERF_OUT" | awk '{print $1}')

            # Remove commas
            CYCLES=$(echo "$CYCLES" | tr -d ',')
            INSTRUCTIONS=$(echo "$INSTRUCTIONS" | tr -d ',')
            CACHE_REFERENCES=$(echo "$CACHE_REFERENCES" | tr -d ',')
            CACHE_MISSES=$(echo "$CACHE_MISSES" | tr -d ',')
            BRANCHES=$(echo "$BRANCHES" | tr -d ',')
            BRANCH_MISSES=$(echo "$BRANCH_MISSES" | tr -d ',')
            CONTEXT_SWITCHES=$(echo "$CONTEXT_SWITCHES" | tr -d ',')
            CPU_MIGRATIONS=$(echo "$CPU_MIGRATIONS" | tr -d ',')

            # Save result
            echo "$ALGO,$THREADS,$INITIAL,$RANGE,$UPDATE,$WORKLOAD,$run,$THROUGHPUT,$CYCLES,$INSTRUCTIONS,$CACHE_REFERENCES,$CACHE_MISSES,$BRANCHES,$BRANCH_MISSES,$CONTEXT_SWITCHES,$CPU_MIGRATIONS" >> "$OUTPUT"

            rm -f "$PERF_OUT" "$RUN_OUTPUT"

            echo "Saved: $OUTPUT"
        done
    done
done

echo ""
echo "============================================================"
echo "ALL EXPERIMENTS COMPLETE"
echo "============================================================"
echo "Output: $OUTPUT"
echo ""
echo "Total expected runs: 84"
echo "Actual rows:"
tail -n +2 "$OUTPUT" | wc -l
