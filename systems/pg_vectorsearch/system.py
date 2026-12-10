"""pg_vectorsearch v0.2.0 on PostgreSQL 18.7 (its own cluster, db/postgres/pg_vectorsearch), one connection in
autocommit.

Session settings, from ParadeDB's benchmark configuration for pg_vectorsearch: the planner is held to the index scan
(enable_seqscan, enable_bitmapscan and enable_sort off), jit off, plan_cache_mode = force_custom_plan. One process
per query: the prism index scan cannot run in parallel."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.experiments import drop_page_cache  # noqa: E402
from common.postgres import Cluster  # noqa: E402

EXTENSIONS = ('vector', 'pg_vectorsearch')
SESSION = {'enable_seqscan': 'off', 'enable_bitmapscan': 'off', 'enable_sort': 'off', 'jit': 'off',
           'plan_cache_mode': 'force_custom_plan'}
INDEX = 'passages_prism'


class PgVectorsearch:
    name, knob = 'pg_vectorsearch', 'nprobe'
    meta = {'session': SESSION, 'storage': 'PLAIN'}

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
