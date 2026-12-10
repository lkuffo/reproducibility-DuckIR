#!/usr/bin/env python3
"""LanceDB, step 1: load the first --rows passages into the `passages` table of a new Lance database.

  db.create_table('passages', data=<Arrow stream of 122,880-row batches in id order>, mode='overwrite')

The rows land in Lance fragments (about 1M rows each) with no index yet."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.config import LOAD_BATCH, argparser, ensure_dirs  # noqa: E402
from common.data import arrow_batches  # noqa: E402
from common.results import Run  # noqa: E402
from systems.lancedb.system import TABLE, LanceDB  # noqa: E402


def main():
    p = argparser(__doc__)
    p.add_argument('--replace', action='store_true', help='overwrite the table if it exists')
    a = p.parse_args()
    ensure_dirs()
    s = LanceDB()
    db = s.open()
    if s.tbl is not None:
        if s.table_rows() == a.rows and not a.replace:
            print(f'{TABLE} already holds {a.rows:,} rows: nothing to do', flush=True)
            return
        if not a.replace:
            raise SystemExit(f'{TABLE} holds {s.table_rows():,} rows, not {a.rows:,}: pass --replace to load it again')
    run = Run(s.name, 'load', f'load_{a.rows}', rows=a.rows, **s.meta)
    t0 = time.perf_counter()
    db.create_table(TABLE, data=arrow_batches(0, a.rows, LOAD_BATCH), mode='overwrite')
    s.open()
    run.finish(load_s=time.perf_counter() - t0, table_rows=s.table_rows())
    s.close()


if __name__ == '__main__':
    main()
