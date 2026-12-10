#!/usr/bin/env python3
"""pg_vectorsearch, step 2 (experiment: index creation): build the prism index on the loaded table, timed.

  CREATE INDEX passages_prism ON passages USING prism (emb vec32_cosine_ops) WITH (nlist = 0)

nlist = 0 (the default) sizes the index at rows / 256 lists of 1-bit RaBitQ codes under a centroid routing tree;
candidates are re-ranked against the full vectors read from the table. The build uses 12 processes
(parallel_workers = 12 on the table, max_parallel_maintenance_workers = 11 plus the leader) and 8 GB of
maintenance_work_mem. An existing index is dropped first. --vacuum runs VACUUM (ANALYZE) before the build, for a
table that inserts have grown (the ingestion experiment) so it is all-visible like a fresh load."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.config import argparser, ensure_dirs  # noqa: E402
from common.experiments import timed_build  # noqa: E402
from systems.pg_vectorsearch.system import INDEX, PgVectorsearch  # noqa: E402

INDEX_OPTIONS = 'nlist = 0'


def index_settings(conn):
    """prism's own description of the index (lists, levels, fan-out, ...), when the function exists."""
    try:
        return {name: setting for name, setting, *_ in conn.execute(f"SELECT * FROM prism_index_settings('{INDEX}')")}
    except Exception as e:  # noqa: BLE001
        return {'error': str(e).splitlines()[0]}


def main():
    p = argparser(__doc__)
    p.add_argument('--tag', default='full', help="names the run build_<tag>: 'full' (the index-creation experiment) "
                                                 "or '50pct' (the start of the ingestion experiment)")
    p.add_argument('--vacuum', action='store_true', help='VACUUM (ANALYZE) the table before the build')
    a = p.parse_args()
    ensure_dirs()
    s = PgVectorsearch()
    conn = s.open()
    conn.execute(f'DROP INDEX IF EXISTS {INDEX}')
    if a.vacuum:
        conn.execute('VACUUM (ANALYZE) passages')

    def build():
        conn.execute(f'CREATE INDEX {INDEX} ON passages USING prism (emb vec32_cosine_ops) WITH ({INDEX_OPTIONS})')

    rec = timed_build(s.name, f'build_{a.tag}', build, rows=s.table_rows(), dataset_rows=a.rows, index=INDEX_OPTIONS,
                      after=lambda: {'index_bytes': conn.execute(f"SELECT pg_relation_size('{INDEX}')").fetchone()[0],
                                     'index_settings': index_settings(conn)}, **s.meta)
    s.close()
    return rec


if __name__ == '__main__':
    main()
