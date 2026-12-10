"""Paths and constants shared by every script.

Paths can be moved with environment variables, so the large files land on the right disk:
  BENCH_ROOT  databases, results, logs and state (default: the repository)
  DATA_DIR    the parquet files, labels and ground truth (default: $BENCH_ROOT/data)
"""
import argparse
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get('BENCH_ROOT', REPO))
DATA_DIR = Path(os.environ.get('DATA_DIR', ROOT / 'data'))
DB_DIR = ROOT / 'db'            # one database per system: duckir.duckdb, postgres/, lancedb/
RESULTS_DIR = ROOT / 'results'  # runs.jsonl, traces/, the CSVs of summarize.py
TMP_DIR = ROOT / 'tmp'          # temporary files of the systems (DuckDB spills, Lance's index build)
OPT_DIR = REPO / 'opt'          # what install/*.sh builds: PostgreSQL and the DuckIR extension

HF_REPO = 'CohereLabs/msmarco-v2.1-embed-english-v3'
N_FULL = 113_520_750  # passages in the dataset (the default of --rows)
DIM = 1024
K = 10                # every search returns the 10 nearest ids; recall@10 against the exact 10
N_QUERIES = 1000      # the first 1,000 of the dataset's 1,677 test queries
THREADS = 12          # one per core of the benchmark machine: DuckDB threads, PostgreSQL build workers, Lance threads
LOAD_BATCH = 122_880  # rows per Arrow batch when loading (one DuckDB row group)
INGEST_BATCH = 10_000  # rows per insert of the ingestion experiment


def add_rows_arg(parser, help='rows of the dataset in play: the first N passages'):
    parser.add_argument('--rows', type=int, default=N_FULL, help=f'{help} (default: all {N_FULL:,})')
    return parser


def argparser(description):
    return add_rows_arg(argparse.ArgumentParser(description=description,
                                                formatter_class=argparse.RawDescriptionHelpFormatter))


def ensure_dirs():
    for d in (DB_DIR, RESULTS_DIR, TMP_DIR):
        d.mkdir(parents=True, exist_ok=True)
