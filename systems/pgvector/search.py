#!/usr/bin/env python3
"""pgvector, step 4 (experiment: vector search without filters): the README's binary-quantization query at every
(probes, re-rank depth) of the sweep, 1,000 queries per pass, cold passes (the blog post's runs).

  SET ivfflat.probes = <probes>;
  SELECT id FROM (SELECT id, emb FROM passages
                  ORDER BY binary_quantize(emb)::bit(1024) <~> binary_quantize(%s::vector) LIMIT <rerank>) c
  ORDER BY emb <=> %s LIMIT 10;

The index scan orders rows by the Hamming distance of their 1-bit codes; the outer query re-ranks the first <rerank>
by exact cosine distance, read from the table. The knob is written <probes>x<rerank>: the sweep keeps the re-rank
depth at 200 (20 x k), past which a deeper re-rank added at most 0.007 recall in the pilots. --experiment
incremental_5050 labels the sweep run on the index that absorbed the second half of the table through inserts."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.config import DIM, K, argparser  # noqa: E402
from common.experiments import add_search_args, parse_knobs, sweep  # noqa: E402
from common.filters import where  # noqa: E402
from systems.pgvector.system import Pgvector  # noqa: E402

GRID = '16x200,32x200,64x200,103x200,256x200,512x200'  # probes x re-rank depth; 103 = sqrt(lists), the README's start


class Search(Pgvector):
    rerank = 200

    def set_knob(self, value):
        probes, self.rerank = (int(v) for v in str(value).split('x'))
        self.conn.execute(f'SET ivfflat.probes = {probes}')

    def sql(self, flt):
        return (f'SELECT id FROM (SELECT id, emb FROM passages{where(flt)} '
                f'ORDER BY binary_quantize(emb)::bit({DIM}) <~> binary_quantize(%s::vector) LIMIT {self.rerank}) c '
                f'ORDER BY emb <=> %s LIMIT {K}')

    def query(self, q, flt):
        return [r[0] for r in self.conn.execute(self.sql(flt), (q, q)).fetchall()]

    def explain(self, q, flt):
        return '\n'.join(r[0] for r in self.conn.execute('EXPLAIN ' + self.sql(flt), (q, q)).fetchall())


def main():
    a = add_search_args(argparser(__doc__), GRID, passes='cold').parse_args()
    s = Search()
    s.open()
    sweep(s, 'none', parse_knobs(a.knobs, str), a.rows, a.passes.split(','), a.experiment, a.budget, a.queries)
    s.close()


if __name__ == '__main__':
    main()
