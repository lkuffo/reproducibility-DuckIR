#!/usr/bin/env python3
"""LanceDB, step 5 (experiment: vector search with relational filters): the same top-10 query with a range filter
(id < x) or a random-label filter (label < t), each class swept over its search_effort grid, 1,000 queries per pass,
cold and warm.

  ds.to_table(columns=['id', '_distance'], nearest=nearest, filter='id < 113521', prefilter=True)   # range 0.1%
  ds.to_table(columns=['id', '_distance'], nearest=nearest, filter='label < 100', prefilter=True)   # random 1%

prefilter=True (LanceDB's default): Lance builds the mask of passing rows from the B-tree indexes on id and label,
scores only those rows in the probed partitions, and stops once it holds k passing rows."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.config import argparser  # noqa: E402
from common.data import has_ground_truth  # noqa: E402
from common.experiments import add_search_args, parse_knobs, sweep  # noqa: E402
from common.filters import FILTERED  # noqa: E402
from systems.lancedb.search import Search  # noqa: E402

# the search_effort grids of the blog post's filtered sweeps, per query class
GRIDS = {
    'range_0.01': '0.6,0.65,0.7,0.75',
    'range_0.1': '0.55,0.6,0.65,0.7,0.75',
    'range_1.0': '0.5,0.55,0.6,0.65,0.7,0.75',
    'range_10.0': '0.2,0.5,0.55,0.6,0.65,0.7,0.75',
    'rand_0.01': '0.6,0.65,0.7,0.75',
    'rand_0.1': '0.55,0.6,0.65,0.7,0.75',
    'rand_1.0': '0.5,0.55,0.6,0.65,0.7,0.75',
    'rand_10.0': '0.35,0.55,0.6,0.65,0.7,0.75',
}


def main():
    p = add_search_args(argparser(__doc__), grid=None)
    p.add_argument('--classes', default=','.join(FILTERED), help=f'query classes to run (default: all of {FILTERED})')
    a = p.parse_args()
    s = Search()
    s.open()
    for cls in a.classes.split(','):
        if not has_ground_truth(cls, a.rows):
            print(f'{cls}: no ground truth at {a.rows:,} rows (too few passing rows), skipped', flush=True)
            continue
        sweep(s, cls, parse_knobs(a.knobs or GRIDS[cls], float), a.rows, a.passes.split(','), a.experiment, a.budget,
              a.queries)
    s.close()


if __name__ == '__main__':
    main()
