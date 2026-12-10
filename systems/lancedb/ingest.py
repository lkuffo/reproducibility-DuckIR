#!/usr/bin/env python3
"""LanceDB, step 3 (experiment: ingestion): insert the passages from --from up to --rows in 10,000-row batches into
the indexed table, from one writer.

Each batch is one tbl.add(). New rows are searchable at once but outside the index (a search scans them flat)
until tbl.optimize() merges them into it; here optimize(cleanup_older_than=0) runs every 500,000 rows (50 batches),
timed as that batch's index time. LanceDB gives no schedule for it; 500,000 stays below the 1M unindexed rows it
warns about. Lance's default merge rewrites every partition when any is far from its target size, and
cleanup_older_than=0 deletes the replaced versions at once (the default 7-day retention kept a copy of the index per
call and filled the disk). The final optimize() is timed apart."""
import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.config import INGEST_BATCH, argparser, ensure_dirs  # noqa: E402
from common.data import arrow_batch  # noqa: E402
from common.experiments import ingest  # noqa: E402
from systems.lancedb.system import LanceDB  # noqa: E402

OPTIMIZE_EVERY_ROWS = 500_000


def main():
    p = argparser(__doc__)
    p.add_argument('--from', dest='start', type=int, default=None,
                   help='first id to insert (default: rows / 2, the table holding the first half)')
    p.add_argument('--batch', type=int, default=INGEST_BATCH, help=f'rows per insert (default: {INGEST_BATCH:,})')
    p.add_argument('--experiment', default='incremental_5050')
    a = p.parse_args()
    ensure_dirs()
    start = a.rows // 2 if a.start is None else a.start
    s = LanceDB()
    s.open()
    have = s.table_rows()
    if have != start:
        raise SystemExit(f'the table holds {have:,} rows, not the first {start:,}: an ingestion already ran on it (finished or interrupted). Load the first half again (load_table.py --rows {start} --replace, then create_index.py; with run_all.sh, delete state/<rows>/lancedb_load_half.done and lancedb_build_half.done)')

    def make_indexed():
        s.tbl.optimize(cleanup_older_than=timedelta(0))
        s.open()

    ingest(s.name, start, a.rows, a.batch, insert=lambda ids, labs, emb: s.tbl.add(arrow_batch(ids, labs, emb)),
           make_indexed=make_indexed, checkpoint=lambda: None, index_every=max(1, OPTIMIZE_EVERY_ROWS // a.batch),
           experiment=a.experiment, optimize_every_rows=OPTIMIZE_EVERY_ROWS, dataset_rows=a.rows, **s.meta)
    s.close()


if __name__ == '__main__':
    main()
