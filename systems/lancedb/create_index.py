#!/usr/bin/env python3
"""LanceDB, step 2 (experiment: index creation): build the IVF_RQ vector index and the two B-tree scalar indexes
on the loaded table, timed together.

  tbl.create_index(metric='cosine', vector_column_name='emb', index_type='IVF_RQ', num_partitions=10650,
                   num_bits=5, sample_rate=256, max_iterations=50, replace=True)
  tbl.create_scalar_index('id', index_type='BTREE');  tbl.create_scalar_index('label', index_type='BTREE')

IVF_RQ ("start with IVF_RQ", LanceDB's guide) with Lance's default 5-bit RaBitQ codes; one global index over every
fragment. num_partitions = sqrt(N) of the dataset (--rows: 10,650 at 113.5M rows), also for the index built on the
first half in the ingestion experiment, as in the post's runs: Lance's own default caps the count at 4,096 to keep
k-means fast, and its issue #4164 proposes sqrt(N) instead. k-means trains on num_partitions x sample_rate vectors
(2.7M). The B-trees on id and label serve the filters (prefilter). An existing index is replaced; its old versions
are cleaned up first so the replaced files do not linger."""
import math
import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.config import argparser, ensure_dirs  # noqa: E402
from common.experiments import timed_build  # noqa: E402
from systems.lancedb.system import DB, TABLE, LanceDB  # noqa: E402

NUM_BITS = 5
SAMPLE_RATE = 256
MAX_ITERATIONS = 50


def num_partitions(rows):
    """sqrt(rows), rounded down to a multiple of 10: 10,650 at 113,520,750 rows, the value the runs used."""
    return max(1, int(math.sqrt(rows) // 10 * 10))


def main():
    p = argparser(__doc__)
    p.add_argument('--tag', default='full', help="names the run build_<tag>: 'full' (the index-creation experiment) "
                                                 "or '50pct' (the start of the ingestion experiment)")
    p.add_argument('--partitions', type=int, default=None, help='IVF partitions (default: sqrt(--rows))')
    a = p.parse_args()
    ensure_dirs()
    s = LanceDB()
    s.open()
    rows = s.table_rows()
    partitions = a.partitions or num_partitions(a.rows)
    if s.ds is not None and s.ds.list_indices():
        s.ds.cleanup_old_versions(older_than=timedelta(0), delete_unverified=True)

    def build():
        s.tbl.create_index(metric='cosine', vector_column_name='emb', index_type='IVF_RQ', num_partitions=partitions,
                           num_bits=NUM_BITS, sample_rate=SAMPLE_RATE, max_iterations=MAX_ITERATIONS, replace=True)
        s.tbl.create_scalar_index('id', index_type='BTREE', replace=True)
        s.tbl.create_scalar_index('label', index_type='BTREE', replace=True)

    def after():  # the index files Lance keeps under the table's _indices directory
        s.open()
        indices = DB / f'{TABLE}.lance' / '_indices'
        return {'index_bytes': sum(f.stat().st_size for f in indices.rglob('*') if f.is_file()),
                'indices': [(i['name'], i.get('type', i.get('index_type'))) for i in s.ds.list_indices()]}

    timed_build(s.name, f'build_{a.tag}', build, rows=rows, dataset_rows=a.rows, index_type='IVF_RQ', num_partitions=partitions,
                num_bits=NUM_BITS, sample_rate=SAMPLE_RATE, max_iterations=MAX_ITERATIONS, after=after, **s.meta)
    s.close()


if __name__ == '__main__':
    main()
