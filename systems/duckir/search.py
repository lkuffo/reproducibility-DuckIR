#!/usr/bin/env python3
"""DuckIR, step 4 (experiment: vector search without filters): the top-10 query at every n_probe of the sweep,
1,000 queries per pass, a cold and a warm pass each.

  SET duckir_vss_n_probe = <n_probe>;
  SELECT id FROM passages ORDER BY array_cosine_distance(emb, ?) LIMIT 10;

The query vector is bound as a BLOB of raw little-endian float32 (DuckIR's BLOB overload of array_cosine_distance).
n_probe is the number of clusters probed in each row group's local index. The optimizer turns the query into
DuckIR's index scan; its plan is recorded with the run. --experiment incremental_5050 labels the sweep run on the
index that absorbed the second half of the table through inserts."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.config import K, argparser  # noqa: E402
from common.experiments import add_search_args, parse_knobs, sweep  # noqa: E402
from common.filters import where  # noqa: E402
from systems.duckir.system import DuckIR, add_db_arg  # noqa: E402

GRID = '2,4,8,16,32,64,256,512'  # the n_probe values of the blog post's unfiltered sweep


class Search(DuckIR):
    """DuckIR's connection plus the knob and the query."""

    def set_knob(self, n_probe):
        self.con.execute(f'SET duckir_vss_n_probe = {int(n_probe)}')

    def sql(self, flt):
        return f'SELECT id FROM passages{where(flt)} ORDER BY array_cosine_distance(emb, ?) LIMIT {K}'

    def query(self, q, flt):
        blob = np.ascontiguousarray(q, dtype='<f4').tobytes()
        return [r[0] for r in self.con.execute(self.sql(flt), [blob]).fetchall()]

    def explain(self, q, flt):
        blob = np.ascontiguousarray(q, dtype='<f4').tobytes()
        return '\n'.join(r[1] for r in self.con.execute('EXPLAIN ' + self.sql(flt), [blob]).fetchall())


def main():
    a = add_search_args(add_db_arg(argparser(__doc__)), GRID).parse_args()
    s = Search(a.db)
    s.open()
    sweep(s, 'none', parse_knobs(a.knobs, int), a.rows, a.passes.split(','), a.experiment, a.budget, a.queries)
    s.close()


if __name__ == '__main__':
    main()
