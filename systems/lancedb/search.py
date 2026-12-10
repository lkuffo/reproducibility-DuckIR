#!/usr/bin/env python3
"""LanceDB, step 4 (experiment: vector search without filters): the top-10 query at every search_effort of the
sweep, 1,000 queries per pass, a cold and a warm pass each.

  nearest = {'column': 'emb', 'q': q, 'k': 10, 'metric': 'cosine', 'search_effort': <effort>, 'refine_factor': 5}
  ds.to_table(columns=['id', '_distance'], nearest=nearest)

search_effort is Lance's knob for how many partitions a query probes: 0.5 is its automatic budget, 1.0 every
partition, with a linear interpolation between them (0.75 probes about half). 0.75 is the largest value swept:
1.0 grew the process to 50 GB on the benchmark machine."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.config import K, argparser  # noqa: E402
from common.experiments import add_search_args, parse_knobs, sweep  # noqa: E402
from common.filters import predicate  # noqa: E402
from systems.lancedb.system import REFINE_FACTOR, LanceDB  # noqa: E402

GRID = '0.2,0.5,0.55,0.6,0.65,0.7,0.75'  # the search_effort values of the blog post's unfiltered sweep


class Search(LanceDB):
    effort = 0.5

    def set_knob(self, effort):
        self.effort = float(effort)

    def scan_args(self, q, flt):
        nearest = {'column': 'emb', 'q': q, 'k': K, 'metric': 'cosine', 'search_effort': self.effort,
                   'refine_factor': REFINE_FACTOR}
        flt_args = {'filter': predicate(flt), 'prefilter': True} if flt else {}
        return {'columns': ['id', '_distance'], 'nearest': nearest, **flt_args}

    def query(self, q, flt):
        return self.ds.to_table(**self.scan_args(q, flt)).column('id').to_pylist()

    def explain(self, q, flt):
        return self.ds.scanner(**self.scan_args(q, flt)).explain_plan(True)


def main():
    a = add_search_args(argparser(__doc__), GRID).parse_args()
    s = Search()
    s.open()
    sweep(s, 'none', parse_knobs(a.knobs, float), a.rows, a.passes.split(','), a.experiment, a.budget, a.queries)
    s.close()


if __name__ == '__main__':
    main()
