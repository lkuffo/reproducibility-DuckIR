#!/usr/bin/env python3
"""pg_vectorsearch, step 5 (experiment: vector search with relational filters): the top-10 query with a range filter
(id < x) or a random-label filter (label < t), each class swept over its nprobe grid, 1,000 queries per pass.

  SELECT id FROM passages WHERE id < 1135208 ORDER BY emb <=> %s LIMIT 10;   -- range 1%
  SELECT id FROM passages WHERE label < 1000 ORDER BY emb <=> %s LIMIT 10;   -- random 10%

pg_vectorsearch applies the filter after the index scan (post-filtering): the scan inflates its top-k by the
filter's estimated selectivity, then drops the rows that fail, so selective filters return fewer than 10 rows and
take seconds per query. The blog post's runs therefore swept the 1% and 10% classes with cold and warm passes, the
0.1% classes with a cold pass only, and skipped 0.01% (the pilots: recall below 0.35 at several seconds per query).
Every pass stops after 20 minutes (--budget). There is no B-tree on id or label."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.config import argparser  # noqa: E402
from common.data import has_ground_truth  # noqa: E402
from common.experiments import add_search_args, parse_knobs, sweep  # noqa: E402
from systems.pg_vectorsearch.search import BUDGET_S, Search  # noqa: E402

# the nprobe grids of the blog post's filtered sweeps, per query class, in the order they ran
GRIDS = {
    'range_1.0': '64,128,256,512,1024,2048',
    'range_10.0': '16,32,64,128,256,512,1024,2048',
    'rand_1.0': '64,128,256,512,1024,2048',
    'rand_10.0': '32,64,128,256,512,1024,2048',
    'range_0.1': '64,128,256,512,1024,2048',
    'rand_0.1': '64,128,256,512,1024,2048',
}
COLD_ONLY = {'range_0.1', 'rand_0.1'}


def main():
    p = add_search_args(argparser(__doc__), grid=None, passes=None, budget=BUDGET_S)
    p.add_argument('--classes', default=','.join(GRIDS), help=f'query classes to run (default: {",".join(GRIDS)})')
    a = p.parse_args()
    s = Search()
    s.open()
    for cls in a.classes.split(','):
        if not has_ground_truth(cls, a.rows):
            print(f'{cls}: no ground truth at {a.rows:,} rows (too few passing rows), skipped', flush=True)
            continue
        passes = a.passes.split(',') if a.passes else (['cold'] if cls in COLD_ONLY else ['cold', 'warm'])
        sweep(s, cls, parse_knobs(a.knobs or GRIDS[cls], int), a.rows, passes, a.experiment, a.budget, a.queries)
    s.close()


if __name__ == '__main__':
    main()
