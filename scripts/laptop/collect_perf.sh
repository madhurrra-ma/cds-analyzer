#!/bin/bash

# ============================================================
# ASCYLIB Performance Data Collector
# First prototype: LL_OPTIK, 1 thread, 1024 elements
# ============================================================

ALGO="LL_OPTIK"
THREADS=1
INITIAL=1024
RANGE=2048
UPDATE=40
WORKLOAD=0
DURATION=4000
REPS=3

OUTPUT="results_test.csv"

# CSV header
echo "algorithm,threads,list_size,range,update_rate,workload,run,throughput_mops,cycles,instructions,cache_references,cache_misses,branches,branch_misses,context_switches,cpu_migrations" > "$OUTPUT"

for ((run=1; run<=REPS; run++))
do
    echo "========================================"
    echo "Running experiment $run / $REPS"
    echo "========================================"

    # Temporary file for perf output
    PERF_OUT=$(mktemp)

    # Run ASCYLIB under perf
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
        2>&1 | tee run_output.txt

    # Extract throughput from ASCYLIB output
    THROUGHPUT=$(grep "#Mops" run_output.txt | tail -1 | awk '{print $2}')

    # Extract performance counters
    CYCLES=$(grep "cycles:u" "$PERF_OUT" | awk '{print $1}')
    INSTRUCTIONS=$(grep "instructions:u" "$PERF_OUT" | awk '{print $1}')
    CACHE_REFERENCES=$(grep "cache-references:u" "$PERF_OUT" | awk '{print $1}')
    CACHE_MISSES=$(grep "cache-misses:u" "$PERF_OUT" | awk '{print $1}')
    BRANCHES=$(grep "branches:u" "$PERF_OUT" | awk '{print $1}')
    BRANCH_MISSES=$(grep "branch-misses:u" "$PERF_OUT" | awk '{print $1}')
    CONTEXT_SWITCHES=$(grep "context-switches:u" "$PERF_OUT" | awk '{print $1}')
    CPU_MIGRATIONS=$(grep "cpu-migrations:u" "$PERF_OUT" | awk '{print $1}')

    # Remove commas from numbers if perf adds them
    CYCLES=$(echo "$CYCLES" | tr -d ',')
    INSTRUCTIONS=$(echo "$INSTRUCTIONS" | tr -d ',')
    CACHE_REFERENCES=$(echo "$CACHE_REFERENCES" | tr -d ',')
    CACHE_MISSES=$(echo "$CACHE_MISSES" | tr -d ',')
    BRANCHES=$(echo "$BRANCHES" | tr -d ',')
    BRANCH_MISSES=$(echo "$BRANCH_MISSES" | tr -d ',')
    CONTEXT_SWITCHES=$(echo "$CONTEXT_SWITCHES" | tr -d ',')
    CPU_MIGRATIONS=$(echo "$CPU_MIGRATIONS" | tr -d ',')

    # Save one row
    echo "$ALGO,$THREADS,$INITIAL,$RANGE,$UPDATE,$WORKLOAD,$run,$THROUGHPUT,$CYCLES,$INSTRUCTIONS,$CACHE_REFERENCES,$CACHE_MISSES,$BRANCHES,$BRANCH_MISSES,$CONTEXT_SWITCHES,$CPU_MIGRATIONS" >> "$OUTPUT"

    rm -f "$PERF_OUT"

    echo ""
    echo "Saved run $run to $OUTPUT"
    echo ""
done

echo "========================================"
echo "Experiment complete!"
echo "========================================"
echo ""
cat "$OUTPUT"
