#!/usr/bin/env bash
# Reproduces the experiments of https://www.lkuffo.com/duckir/
# Usage: ./run_all.sh                                  every system, the full dataset
#        SYSTEMS="duckir lancedb" ./run_all.sh         some systems
#        ROWS=1000000 ./run_all.sh                     the first 1M passages only (a smoke test)
#        KEEP_DB=1 ./run_all.sh                        keep each system's database when it is done
#        FRESH=1 ./run_all.sh                          reload the full table before the scratch index build (step 5)
#                                                      instead of building on the table the ingestion grew
#        PY=.venv/bin/python ./run_all.sh             run the scripts with this interpreter (default: uv run python)
#
# Per system, in this order (each step is one standalone script under systems/<system>/):
#   1. load_table      the first half of the rows
#   2. create_index    the index on that half                        -> build_50pct
#   3. ingest          the other half, in 10,000-row batches         -> the ingestion experiment
#   4. search          unfiltered sweep on the index that grew       -> incremental_5050
#   5. create_index    the index again, from scratch, on every row   -> the index-creation experiment
#   6. search          unfiltered sweep                              -> search
#   7. filtered_search the eight filtered classes                    -> search
# pgvector's filtered_search covers the 10% classes only (as in the post); DUCKIR_QUANTIZATION=u8 builds DuckIR's
# 1-byte index instead of the post's 4-bit one.
# A finished step leaves state/<rows>/<system>_<step>.done and is skipped on the next run, so an interrupted run
# resumes (each dataset size has its own state; the results carry their dataset size). Each step logs to
# logs/<rows>/<system>_<step>.log. An ingestion that was interrupted cannot resume: delete its system's
# load_half and build_half markers so the half table is loaded again. A system's database is deleted once it is
# done (results stay in results/), since the full dataset does not leave room for two of them on a 2 TB disk;
# KEEP_DB=1 keeps it.
set -euo pipefail
cd "$(dirname "$0")"

SYSTEMS="${SYSTEMS:-duckir pg_vectorsearch pgvector lancedb}"
ROWS="${ROWS:-113520750}"
HALF=$((ROWS / 2))
PY="${PY:-uv run python}"
ROOT="${BENCH_ROOT:-$PWD}"
export BENCH_ROOT="$ROOT"
STATE="$ROOT/state/$ROWS"
LOGS="$ROOT/logs/$ROWS"
mkdir -p "$STATE" "$LOGS"

step() {  # step <name> <command...>: once; its log in logs/<rows>/, its marker in state/<rows>/
    local name=$1; shift
    if [[ -f "$STATE/$name.done" ]]; then
        echo "[skip] $name"; return
    fi
    echo "[$(date '+%F %T')] $name"
    if "$@" > "$LOGS/$name.log" 2>&1; then
        touch "$STATE/$name.done"
    else
        echo "FAILED: $name (see $LOGS/$name.log)"; exit 1
    fi
}

db_of() {  # the database directory of a system
    case "$1" in
        duckir) echo "$ROOT/db/duckir.duckdb" ;;
        pg_vectorsearch|pgvector) echo "$ROOT/db/postgres/$1" ;;
        lancedb) echo "$ROOT/db/lancedb" ;;
    esac
}

cleanup() {  # delete a system's database once its steps are done
    local db; db=$(db_of "$1")
    [[ -n "${KEEP_DB:-}" ]] && return
    echo "[clean] $db"
    rm -rf "$db" "$db.wal"
}

step setup_data          $PY scripts/setup_data.py --rows "$ROWS"
step ground_truth        $PY scripts/setup_ground_truth.py --rows "$ROWS"

for system in $SYSTEMS; do
    S=systems/$system
    case $system in
        duckir|pg_vectorsearch|pgvector|lancedb)
            vacuum=; [[ $system == pg_vectorsearch || $system == pgvector ]] && vacuum=--vacuum
            quant=; [[ $system == duckir && -n "${DUCKIR_QUANTIZATION:-}" ]] && quant="--quantization $DUCKIR_QUANTIZATION"
            step ${system}_load_half         $PY $S/load_table.py --rows "$HALF" --replace
            step ${system}_build_half        $PY $S/create_index.py --rows "$ROWS" --tag 50pct $quant
            step ${system}_ingest            $PY $S/ingest.py --rows "$ROWS" --from "$HALF"
            step ${system}_search_incr       $PY $S/search.py --rows "$ROWS" --experiment incremental_5050
            if [[ -n "${FRESH:-}" ]]; then
                step ${system}_load_full     $PY $S/load_table.py --rows "$ROWS" --replace
                vacuum=
            fi
            step ${system}_build_full        $PY $S/create_index.py --rows "$ROWS" --tag full $vacuum $quant
            step ${system}_search            $PY $S/search.py --rows "$ROWS"
            step ${system}_filtered_search   $PY $S/filtered_search.py --rows "$ROWS" ;;
        *) echo "unknown system: $system"; exit 1 ;;
    esac
    cleanup "$system"
done

$PY scripts/summarize.py --rows "$ROWS"
