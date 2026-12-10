#!/usr/bin/env python3
"""DuckIR, step 2 (experiment: index creation): build the DUCKIR_VSS index on the loaded `passages` table, timed.

  CREATE INDEX idx ON passages USING DUCKIR_VSS (emb) WITH (metric = 'cosine', quantization = 'u4', seed = 42)

One local IVF index per row group (122,880 rows) under one logical index; 4-bit SAQ-PDX codes (quantization = 'u4',
half a byte per dimension, the post's index; --quantization u8 builds the 1-byte variant the post also shows), paging
and cluster sketches on (the defaults). An existing index is dropped first (with a CHECKPOINT), so the build starts
from nothing; the timed part is the CREATE INDEX and the CHECKPOINT that persists it."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.config import argparser, ensure_dirs  # noqa: E402
from common.experiments import timed_build  # noqa: E402
from systems.duckir.system import INDEX, QUANTIZATION, DuckIR, add_db_arg  # noqa: E402


def index_options(quantization):
    return f"metric = 'cosine', quantization = '{quantization}', seed = 42"


def main():
    p = add_db_arg(argparser(__doc__))
    p.add_argument('--tag', default='full', help="names the run build_<tag>: 'full' (the index-creation experiment) "
                                                 "or '50pct' (the start of the ingestion experiment)")
    p.add_argument('--quantization', default=QUANTIZATION, choices=['u4', 'u8'],
                   help=f"the index's codes: u4 (4-bit SAQ-PDX, the post's) or u8 (default: {QUANTIZATION})")
    a = p.parse_args()
    options = index_options(a.quantization)
    ensure_dirs()
    s = DuckIR(a.db)
    con = s.open()
    con.execute(f'DROP INDEX IF EXISTS {INDEX}')
    con.execute('CHECKPOINT')
    before = s.index_bytes()

    def build():
        con.execute(f'CREATE INDEX {INDEX} ON passages USING DUCKIR_VSS (emb) WITH ({options})')
        con.execute('CHECKPOINT')

    timed_build(s.name, f'build_{a.tag}', build, rows=s.table_rows(), dataset_rows=a.rows, index=options,
                quantization=a.quantization, after=lambda: {'index_bytes': s.index_bytes() - before}, **s.SETTINGS)
    s.close()


if __name__ == '__main__':
    main()
