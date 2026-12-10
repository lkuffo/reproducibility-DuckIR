#!/usr/bin/env python3
"""DuckIR, step 1: load the first --rows passages into the `passages` table of a new DuckDB database.

The rows arrive as 122,880-row Arrow batches (one DuckDB row group each) in id order, inserted through DuckDB's
replacement scan, with a CHECKPOINT every 10 batches and at the end."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.config import DIM, LOAD_BATCH, argparser, ensure_dirs  # noqa: E402
from common.data import arrow_batch, stream_rows  # noqa: E402
from common.results import Run  # noqa: E402
from systems.duckir.system import DuckIR, add_db_arg  # noqa: E402


def load(con, rows):
    con.execute(f'CREATE TABLE passages (id BIGINT, label SMALLINT, emb FLOAT[{DIM}])')
    for i, (ids, labs, emb) in enumerate(stream_rows(0, rows, LOAD_BATCH)):
        t = arrow_batch(ids, labs, emb)  # noqa: F841 (DuckDB's replacement scan reads the local variable `t`)
        con.execute('INSERT INTO passages SELECT * FROM t')
        if i % 10 == 9:
            con.execute('CHECKPOINT')
    con.execute('CHECKPOINT')


def main():
    p = add_db_arg(argparser(__doc__))
    p.add_argument('--replace', action='store_true', help='delete the database file if it exists')
    a = p.parse_args()
    ensure_dirs()
    s = DuckIR(a.db)
    if s.db.exists():
        if not a.replace:
            raise SystemExit(f'{s.db} exists: pass --replace to load it again')
        for f in s.files():
            f.unlink(missing_ok=True)
    con = s.open()
    run = Run(s.name, 'load', f'load_{a.rows}', rows=a.rows, **s.meta)
    t0 = time.perf_counter()
    load(con, a.rows)
    run.finish(load_s=time.perf_counter() - t0, table_rows=s.table_rows())
    s.close()


if __name__ == '__main__':
    main()
