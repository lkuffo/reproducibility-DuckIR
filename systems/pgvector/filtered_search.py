#!/usr/bin/env python3
"""pgvector, step 5 (experiment: vector search with relational filters): the binary-quantization query with a range
filter (id < x) or a random-label filter (label < t) at 10% of the rows passing, swept over the (probes, re-rank
depth) grid, 1,000 queries per pass, a cold pass per value.

  SET ivfflat.iterative_scan = relaxed_order;  SET ivfflat.probes = 103;
  SELECT id FROM (SELECT id, emb FROM passages WHERE label < 1000
                  ORDER BY binary_quantize(emb)::bit(1024) <~> binary_quantize(%s::vector) LIMIT 200) c
  ORDER BY emb <=> %s LIMIT 10;                                                     -- random 10%

The filter is checked on each candidate row as the scan returns it; with iterative scans (relaxed order) the scan
keeps probing lists, up to all of them (the default ivfflat.max_probes), until 200 rows pass. The blog post's runs
swept the 10% classes only: at 1% every query already went beyond 10 s, so the 1% classes were stopped and 0.1% and
0.01% were not run. Every pass stops after 20 minutes (--budget)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.config import argparser  # noqa: E402
from common.data import has_ground_truth  # noqa: E402
from common.experiments import add_search_args, parse_knobs, sweep  # noqa: E402
from systems.pgvector.search import GRID, Search  # noqa: E402

GRIDS = {'rand_10.0': GRID, 'range_10.0': GRID}  # the classes the post swept, with the unfiltered grid
BUDGET_S = 1200


def main():
    p = add_search_args(argparser(__doc__), grid=None, passes='cold', budget=BUDGET_S)
    p.add_argument('--classes', default=','.join(GRIDS), help=f'query classes to run (default: {",".join(GRIDS)})')
    a = p.parse_args()
    s = Search()
    s.open()
    for cls in a.classes.split(','):
        if not has_ground_truth(cls, a.rows):
            print(f'{cls}: no ground truth at {a.rows:,} rows (too few passing rows), skipped', flush=True)
            continue
        sweep(s, cls, parse_knobs(a.knobs or GRIDS.get(cls, GRID), str), a.rows, a.passes.split(','), a.experiment,
              a.budget, a.queries)
    s.close()


if __name__ == '__main__':
    main()
