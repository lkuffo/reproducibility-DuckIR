#!/usr/bin/env python3
"""DuckIR, step 5 (experiment: vector search with relational filters): the same top-10 query with a range filter
(id < x) or a random-label filter (label < t) at 0.01%, 0.1%, 1% and 10% of the rows passing, each class swept over
its n_probe grid, 1,000 queries per pass, cold and warm.

  SELECT id FROM passages WHERE id < 113521 ORDER BY array_cosine_distance(emb, ?) LIMIT 10;   -- range 0.1%
  SELECT id FROM passages WHERE label < 100 ORDER BY array_cosine_distance(emb, ?) LIMIT 10;   -- random 1%

DuckDB's table scan applies the filter (row groups are skipped by their min/max statistics) and DuckIR searches the
passing rows of each remaining row group. There is no secondary index on id or label."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.config import argparser  # noqa: E402
from common.data import has_ground_truth  # noqa: E402
from common.experiments import add_search_args, parse_knobs, sweep  # noqa: E402
from common.filters import FILTERED  # noqa: E402
from systems.duckir.search import Search  # noqa: E402
from systems.duckir.system import add_db_arg  # noqa: E402

# the n_probe grids of the blog post's filtered sweeps, per query class
GRIDS = {
    'range_0.01': '4,8,16,32,64,128',
    'range_0.1': '8,16,32,64,128,256,512',
    'range_1.0': '4,8,16,32,64,128,256',
    'range_10.0': '4,8,16,32,64,128,256,512',
    'rand_0.01': '1,2,4,8,16',
    'rand_0.1': '1,2,4,8,16,32',
    'rand_1.0': '2,4,8,16,32,64,128',
    'rand_10.0': '2,4,8,16,32,64,128',
}


def main():
    p = add_search_args(add_db_arg(argparser(__doc__)), grid=None)
    p.add_argument('--classes', default=','.join(FILTERED), help=f'query classes to run (default: all of {FILTERED})')
    a = p.parse_args()
    s = Search(a.db)
    s.open()
    for cls in a.classes.split(','):
        if not has_ground_truth(cls, a.rows):
            print(f'{cls}: no ground truth at {a.rows:,} rows (too few passing rows), skipped', flush=True)
            continue
        sweep(s, cls, parse_knobs(a.knobs or GRIDS[cls], int), a.rows, a.passes.split(','), a.experiment, a.budget,
              a.queries)
    s.close()


if __name__ == '__main__':
    main()
