#!/usr/bin/env python3
"""pgvector, step 1: load the first --rows passages into the `passages` table of pgvector's own PostgreSQL cluster,
exactly as pg_vectorsearch's is loaded (STORAGE PLAIN, one binary COPY in id order, FREEZE, VACUUM (ANALYZE):
systems/pg_vectorsearch/load_table.py and common/postgres.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.config import argparser, ensure_dirs  # noqa: E402
from systems.pg_vectorsearch.load_table import load_if_needed  # noqa: E402
from systems.pgvector.system import Pgvector  # noqa: E402


def main():
    p = argparser(__doc__)
    p.add_argument('--replace', action='store_true', help='drop and reload the table if it exists')
    a = p.parse_args()
    ensure_dirs()
    s = Pgvector()
    s.open()
    load_if_needed(s, a.rows, a.replace)
    s.close()


if __name__ == '__main__':
    main()
