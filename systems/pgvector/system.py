"""pgvector 0.8.7 on PostgreSQL 18.7 (its own cluster, db/postgres/pgvector, loaded like pg_vectorsearch's), one
connection in autocommit.

Session: ivfflat.iterative_scan = relaxed_order, so a filtered scan keeps probing lists (up to ivfflat.max_probes,
left at its default) until enough rows pass. One process per query: the IVFFlat index scan cannot run in parallel."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.experiments import drop_page_cache  # noqa: E402
from common.postgres import Cluster  # noqa: E402

EXTENSIONS = ('vector',)
SESSION = {'ivfflat.iterative_scan': 'relaxed_order'}
INDEX = 'passages_ivf_bq'


class Pgvector:
    name, knob = 'pgvector', 'probes'
    meta = {'session': SESSION, 'storage': 'PLAIN', 'index': 'ivfflat', 'quantization': 'binary'}

    def __init__(self):
        self.cluster, self.conn = Cluster(self.name, EXTENSIONS, SESSION), None

    def open(self):
        self.conn = self.cluster.open()
        return self.conn

    def close(self):
        self.cluster.close()
        self.conn = None

    def files(self):
        return self.cluster.files()

    def restart_cold(self):
        self.close()
        drop_page_cache(self.files())
        self.open()

    def table_rows(self):
        return self.cluster.table_rows()

    def table_state(self):
        return self.cluster.table_state()

    def set_table_state(self, rows, status):
        self.cluster.set_table_state(rows, status)
