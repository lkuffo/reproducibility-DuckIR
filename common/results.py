"""How results are recorded: one summary line per run in results/runs.jsonl, and one parquet trace per run
(per query, or per insert batch) under results/traces/<system>/<experiment>/<name>.parquet."""
import json
import os
import time

import pyarrow as pa
import pyarrow.parquet as pq

from common.config import RESULTS_DIR

RUNS = RESULTS_DIR / 'runs.jsonl'


class Run:
    def __init__(self, system, experiment, name, **meta):
        self.dir = RESULTS_DIR / 'traces' / system / experiment
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / f'{name}.parquet'
        self.meta = {'system': system, 'experiment': experiment, 'name': name, **meta}
        self.rows = []
        self.start = time.time()
        print(f'[{time.strftime("%H:%M:%S")}] {system} {experiment}/{name} started', flush=True)

    def add(self, **row):
        self.rows.append(row)

    def flush(self):
        """Writes the trace so far, so a run stopped midway keeps it (finish() rewrites it whole)."""
        if self.rows:
            pq.write_table(pa.Table.from_pylist(self.rows), self.path)

    def finish(self, **summary):
        self.flush()
        rec = {**self.meta, **summary, 'items': len(self.rows), 'trace': str(self.path) if self.rows else None,
               'wall_s': round(time.time() - self.start, 3),
               'started': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.start))}
        os.makedirs(RUNS.parent, exist_ok=True)
        with open(RUNS, 'a') as f:
            f.write(json.dumps(rec) + '\n')
        shown = {k: v for k, v in rec.items() if k not in ('trace', 'plan')}
        print(f'[{time.strftime("%H:%M:%S")}] {json.dumps(shown)}', flush=True)
        return rec
