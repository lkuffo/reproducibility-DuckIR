#!/usr/bin/env python3
"""pg_vectorsearch, step 4 (experiment: vector search without filters): the top-10 query at every nprobe of the
sweep, 1,000 queries per pass, a cold and a warm pass each.

  SET prism.nprobe = <nprobe>;
  SELECT id FROM passages ORDER BY emb <=> %s LIMIT 10;

The vector is sent as a pgvector `vector` parameter through psycopg 3. A pass stops after 20 minutes (--budget), the
cap the blog post's runs used for the PostgreSQL systems; a point that hit it keeps the queries it completed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.config import K, argparser  # noqa: E402
from common.experiments import add_search_args, parse_knobs, sweep  # noqa: E402
from common.filters import where  # noqa: E402
from systems.pg_vectorsearch.system import PgVectorsearch  # noqa: E402

GRID = '16,32,64,128,256,512,1024,2048,4096'  # the nprobe values of the blog post's unfiltered sweep
BUDGET_S = 1200


class Search(PgVectorsearch):
    def set_knob(self, nprobe):
        self.conn.execute(f'SET prism.nprobe = {int(nprobe)}')

    def sql(self, flt):
        return f'SELECT id FROM passages{where(flt)} ORDER BY emb <=> %s LIMIT {K}'

    def query(self, q, flt):
        return [r[0] for r in self.conn.execute(self.sql(flt), (q,)).fetchall()]

    def explain(self, q, flt):
        return '\n'.join(r[0] for r in self.conn.execute('EXPLAIN ' + self.sql(flt), (q,)).fetchall())


def main():
    a = add_search_args(argparser(__doc__), GRID, budget=BUDGET_S).parse_args()
    s = Search()
    s.open()
    sweep(s, 'none', parse_knobs(a.knobs, int), a.rows, a.passes.split(','), a.experiment, a.budget, a.queries)
    s.close()


if __name__ == '__main__':
    main()
