#!/usr/bin/env python3
"""pgvector, step 2 (experiment: index creation): build an IVFFlat index over binary-quantized vectors, timed.

  SET maintenance_work_mem = '24GB';
  CREATE INDEX passages_ivf_bq ON passages
    USING ivfflat ((binary_quantize(emb)::bit(1024)) bit_hamming_ops) WITH (lists = 10655);

pgvector's README advice at scale: "use binary quantization for indexes (with re-ranking for search)". A
full-precision IVFFlat or HNSW index does not fit next to the 930 GB table on the benchmark machine. lists =
sqrt(rows in the table), the README's starting point above 1M rows: 10,655 on the full table, 7,534 on the first
half (the ingestion experiment). k-means runs single-threaded on 50 samples per list and keeps a float per
(sample, list): 22 GB at 10,655 lists, hence maintenance_work_mem 24 GB for this build (8 GB in the cluster
config). Assigning the rows and writing the index use 11 workers plus the leader. --vacuum runs VACUUM (ANALYZE)
before the build, for a table that inserts have grown."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.config import DIM, argparser, ensure_dirs  # noqa: E402
from common.experiments import timed_build  # noqa: E402
from systems.pgvector.system import INDEX, Pgvector  # noqa: E402

BUILD_MAINTENANCE_WORK_MEM = '24GB'


def main():
    p = argparser(__doc__)
    p.add_argument('--tag', default='full', help="names the run build_<tag>: 'full' (the index-creation experiment) "
                                                 "or '50pct' (the start of the ingestion experiment)")
    p.add_argument('--vacuum', action='store_true', help='VACUUM (ANALYZE) the table before the build')
    p.add_argument('--lists', type=int, default=None, help='IVFFlat lists (default: round(sqrt(rows)))')
    a = p.parse_args()
    ensure_dirs()
    s = Pgvector()
    conn = s.open()
    rows = s.table_rows()
    lists = a.lists or round(math.sqrt(rows))
    conn.execute(f'DROP INDEX IF EXISTS {INDEX}')
    if a.vacuum:
        conn.execute('VACUUM (ANALYZE) passages')
    conn.execute(f"SET maintenance_work_mem = '{BUILD_MAINTENANCE_WORK_MEM}'")

    def build():
        conn.execute(f'CREATE INDEX {INDEX} ON passages USING ivfflat ((binary_quantize(emb)::bit({DIM})) '
                     f'bit_hamming_ops) WITH (lists = {lists})')

    timed_build(s.name, f'build_{a.tag}', build, rows=rows, dataset_rows=a.rows, lists=lists,
                build_maintenance_work_mem=BUILD_MAINTENANCE_WORK_MEM,
                after=lambda: {'index_bytes': conn.execute(f"SELECT pg_relation_size('{INDEX}')").fetchone()[0]}, **s.meta)
    s.close()


if __name__ == '__main__':
    main()
