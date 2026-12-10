#!/usr/bin/env python3
"""pg_vectorsearch, step 1: load the first --rows passages into the `passages` table of the PostgreSQL cluster.

  CREATE TABLE passages (id bigint NOT NULL, label smallint NOT NULL, emb vector(1024) STORAGE PLAIN NOT NULL)

Each vector is stored inline in its row (STORAGE PLAIN, as pg_vectorsearch's README recommends; the default would
TOAST it). One binary COPY stream in id order, FREEZE, then VACUUM (ANALYZE); see common/postgres.py."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.config import argparser, ensure_dirs  # noqa: E402
from common.postgres import load_table  # noqa: E402
from common.results import Run  # noqa: E402
from systems.pg_vectorsearch.system import PgVectorsearch  # noqa: E402


def load_if_needed(s, rows, replace):
    """Loads the table unless it already holds exactly `rows` rows. Returns True when it loaded."""
    have = s.table_rows()
    if have == rows and not replace:
        print(f'passages already holds {rows:,} rows: nothing to do', flush=True)
        return False
    if have is not None and not replace:
        raise SystemExit(f'passages holds {have:,} rows, not {rows:,}: pass --replace to load it again')
    run = Run(s.name, 'load', f'load_{rows}', rows=rows, **s.meta)
    t0 = time.perf_counter()
    load_table(s.conn, rows)
    run.finish(load_s=time.perf_counter() - t0, table_rows=s.table_rows())
    return True


def main():
    p = argparser(__doc__)
    p.add_argument('--replace', action='store_true', help='drop and reload the table if it exists')
    a = p.parse_args()
    ensure_dirs()
    s = PgVectorsearch()
    s.open()
    load_if_needed(s, a.rows, a.replace)
    s.close()


if __name__ == '__main__':
    main()
