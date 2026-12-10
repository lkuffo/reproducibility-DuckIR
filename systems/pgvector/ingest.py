#!/usr/bin/env python3
"""pgvector, step 3 (experiment: ingestion): insert the passages from --from up to --rows in 10,000-row batches into
the indexed table, from one connection.

Each batch is one binary COPY, committed at once (autocommit): a row is in the IVFFlat index when its batch commits
(the inserts maintain the index; no separate step, so the per-batch index time is 0). A new row goes to the list
of its nearest centroid; the centroids never move and the lists never split (only REINDEX re-clusters). The final
CHECKPOINT is timed apart."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.config import INGEST_BATCH, argparser, ensure_dirs  # noqa: E402
from common.experiments import ingest  # noqa: E402
from common.postgres import insert_batch  # noqa: E402
from systems.pgvector.system import Pgvector  # noqa: E402


def main():
    p = argparser(__doc__)
    p.add_argument('--from', dest='start', type=int, default=None,
                   help='first id to insert (default: rows / 2, the table holding the first half)')
    p.add_argument('--batch', type=int, default=INGEST_BATCH, help=f'rows per insert (default: {INGEST_BATCH:,})')
    p.add_argument('--experiment', default='incremental_5050')
    a = p.parse_args()
    ensure_dirs()
    start = a.rows // 2 if a.start is None else a.start
    s = Pgvector()
    conn = s.open()
    have, status = s.table_state()
    if have != start or status != 'loaded':
        raise SystemExit(f'the table holds {have:,} rows, not the first {start:,}: an ingestion already ran on it (finished or '
                         f'interrupted). Load the first half again (load_table.py --rows {start} --replace, then '
                         f'create_index.py; with run_all.sh, delete state/<rows>/pgvector_load_half.done and '
                         f'pgvector_build_half.done)')
    s.set_table_state(start, 'ingesting')
    ingest(s.name, start, a.rows, a.batch, insert=lambda ids, labs, emb: insert_batch(conn, ids, labs, emb),
           make_indexed=lambda: None, checkpoint=lambda: conn.execute('CHECKPOINT'), experiment=a.experiment,
           dataset_rows=a.rows, **s.meta)
    s.set_table_state(a.rows, 'ingested')
    s.close()


if __name__ == '__main__':
    main()
