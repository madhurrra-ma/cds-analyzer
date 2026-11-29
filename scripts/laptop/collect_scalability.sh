
#!/bin/bash

# ============================================================
# ASCYLIB Scalability Data Collector
#
# Usage:
#   ./collect_scalability.sh ALGORITHM LIST_SIZE
#
# Example:
#   ./collect_scalability.sh LL_LAZY 64
#
# ============================================================

# ------------------------------------------------------------
# Experiment parameters
# ------------------------------------------------------------

ALGO=${1:-LL_OPTIK}
INITIAL=${2:-1024}

# Range is twice the initial list size
RANGE=$((INITIAL * 2))

UPDATE=40
WORKLOAD=2
DURATION=4000
REPS=3

# Output file depends on algorithm and list size
OUTPUT="scalability_${ALGO}_i${INITIAL}_skewed.csv"

# Thread counts to test
THREAD_LIST=(1 2 4 8 12 16 18)


# ------------------------------------------------------------
# Check arguments
# ------------------------------------------------------------

if [ -z "$1" ] || [ -z "$2" ]; then
    echo "Usage:"
    echo "  ./collect_scalability.sh ALGORITHM LIST_SIZE"
    echo ""
    echo "Example:"
    echo "  ./collect_scalability.sh LL_LAZY 64"
    exit 1
fi


# ------------------------------------------------------------
# Print experiment information
# ------------------------------------------------------------

echo "=============================================="
echo "ASCYLIB SCALABILITY EXPERIMENT"
echo "=============================================="
echo "Algorithm     : $ALGO"
echo "List size     : $INITIAL"
echo "Range         : $RANGE"
echo "Update rate   : $UPDATE%"
echo "Workload      : $WORKLOAD (uniform)"
echo "Duration      : $DURATION ms"
echo "Repetitions   : $REPS"
echo "Threads       : ${THREAD_LIST[*]}"
echo "Output file   : $OUTPUT"
echo "=============================================="
echo ""


# ------------------------------------------------------------
# Create CSV header
# ------------------------------------------------------------

echo "algorithm,threads,list_size,range,update_rate,workload,run,throughput_mops,cycles,instructions,cache_references,cache_misses,branches,branch_misses,context_switches,cpu_migrations" > "$OUTPUT"


# ------------------------------------------------------------
# Run experiments
# ------------------------------------------------------------

for THREADS in "${THREAD_LIST[@]}"
do

    echo ""
    echo "##############################################"
    echo "Threads = $THREADS"
    echo "##############################################"

    for ((run=1; run<=REPS; run++))
    do

        echo ""
        echo "----------------------------------------------"
        echo "Algorithm = $ALGO"
        echo "List size = $INITIAL"
        echo "Threads   = $THREADS"
        echo "Run       = $run / $REPS"
        echo "----------------------------------------------"

        # Temporary file for perf statistics
        PERF_OUT=$(mktemp)

        # Temporary file for ASCYLIB output
        PROGRAM_OUT=$(mktemp)


        # ----------------------------------------------------
        # Run ASCYLIB under perf
        # ----------------------------------------------------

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
            > "$PROGRAM_OUT" 2>&1


        # ----------------------------------------------------
        # Show benchmark output
        # ----------------------------------------------------

        cat "$PROGRAM_OUT"


        # ----------------------------------------------------
        # Extract throughput
        # ----------------------------------------------------

        THROUGHPUT=$(grep "#Mops" "$PROGRAM_OUT" | tail -1 | awk '{print $2}')


        # ----------------------------------------------------
        # Extract perf counters
        # ----------------------------------------------------

        CYCLES=$(grep "cycles:u" "$PERF_OUT" | awk '{print $1}')
        INSTRUCTIONS=$(grep "instructions:u" "$PERF_OUT" | awk '{print $1}')
        CACHE_REFERENCES=$(grep "cache-references:u" "$PERF_OUT" | awk '{print $1}')
        CACHE_MISSES=$(grep "cache-misses:u" "$PERF_OUT" | awk '{print $1}')
        BRANCHES=$(grep "branches:u" "$PERF_OUT" | awk '{print $1}')
        BRANCH_MISSES=$(grep "branch-misses:u" "$PERF_OUT" | awk '{print $1}')
        CONTEXT_SWITCHES=$(grep "context-switches:u" "$PERF_OUT" | awk '{print $1}')
        CPU_MIGRATIONS=$(grep "cpu-migrations:u" "$PERF_OUT" | awk '{print $1}')


        # ----------------------------------------------------
        # Remove commas from perf numbers
        # ----------------------------------------------------

        CYCLES=$(echo "$CYCLES" | tr -d ',')
        INSTRUCTIONS=$(echo "$INSTRUCTIONS" | tr -d ',')
        CACHE_REFERENCES=$(echo "$CACHE_REFERENCES" | tr -d ',')
        CACHE_MISSES=$(echo "$CACHE_MISSES" | tr -d ',')
        BRANCHES=$(echo "$BRANCHES" | tr -d ',')
        BRANCH_MISSES=$(echo "$BRANCH_MISSES" | tr -d ',')
        CONTEXT_SWITCHES=$(echo "$CONTEXT_SWITCHES" | tr -d ',')
        CPU_MIGRATIONS=$(echo "$CPU_MIGRATIONS" | tr -d ',')


        # ----------------------------------------------------
        # Save result to CSV
        # ----------------------------------------------------

        echo "$ALGO,$THREADS,$INITIAL,$RANGE,$UPDATE,$WORKLOAD,$run,$THROUGHPUT,$CYCLES,$INSTRUCTIONS,$CACHE_REFERENCES,$CACHE_MISSES,$BRANCHES,$BRANCH_MISSES,$CONTEXT_SWITCHES,$CPU_MIGRATIONS" >> "$OUTPUT"


        # ----------------------------------------------------
        # Clean temporary files
        # ----------------------------------------------------

        rm -f "$PERF_OUT"
        rm -f "$PROGRAM_OUT"

    done
done


# ------------------------------------------------------------
# Experiment complete
# ------------------------------------------------------------

echo ""
echo "=============================================="
echo "EXPERIMENT COMPLETE"
echo "=============================================="
echo ""
echo "Output file:"
echo "$OUTPUT"
echo ""

echo "Number of lines in CSV:"
wc -l "$OUTPUT"

echo ""
echo "First few rows:"
head -5 "$OUTPUT"

echo ""
echo "=============================================="
echo "DONE"
echo "=============================================="
