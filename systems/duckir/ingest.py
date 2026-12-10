#!/usr/bin/env python3
"""DuckIR, step 3 (experiment: ingestion): insert the passages from --from up to --rows in 10,000-row batches into the
indexed `passages` table, from one writer.

Each batch is one INSERT (an Arrow batch through DuckDB's replacement scan) followed by
  CALL duckir_vss_sync_index('idx')
so the batch is in the index before the next one; both are timed per batch. DuckDB checkpoints on its own every
32 GB of WAL (checkpoint_threshold); the final CHECKPOINT is timed apart."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.config import INGEST_BATCH, argparser, ensure_dirs  # noqa: E402
from common.data import arrow_batch  # noqa: E402
from common.experiments import ingest  # noqa: E402
from systems.duckir.system import INDEX, DuckIR, add_db_arg  # noqa: E402


def main():
    p = add_db_arg(argparser(__doc__))
    p.add_argument('--from', dest='start', type=int, default=None,
                   help='first id to insert (default: rows / 2, the table holding the first half)')
    p.add_argument('--batch', type=int, default=INGEST_BATCH, help=f'rows per insert (default: {INGEST_BATCH:,})')
    p.add_argument('--experiment', default='incremental_5050')
    a = p.parse_args()
    ensure_dirs()
    start = a.rows // 2 if a.start is None else a.start
    s = DuckIR(a.db)
    con = s.open()
    have = s.table_rows()
    if have != start:
        raise SystemExit(f'the table holds {have:,} rows, not the first {start:,}: an ingestion already ran on it (finished or interrupted). Load the first half again (load_table.py --rows {start} --replace, then create_index.py; with run_all.sh, delete state/<rows>/duckir_load_half.done and duckir_build_half.done)')

    def insert(ids, labs, emb):
        t = arrow_batch(ids, labs, emb)  # noqa: F841 (read by the replacement scan)
        con.execute('INSERT INTO passages SELECT * FROM t')

    ingest(s.name, start, a.rows, a.batch, insert, make_indexed=lambda: con.execute(f"CALL duckir_vss_sync_index('{INDEX}')"),
           checkpoint=lambda: con.execute('CHECKPOINT'), experiment=a.experiment, dataset_rows=a.rows, **s.meta)
    s.close()


if __name__ == '__main__':
    main()
