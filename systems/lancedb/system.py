"""LanceDB OSS 0.42.1 (embedded) on Lance 15.0.0: the table is written through lancedb and searched through pylance
(Lance's Python API), which exposes the query options. 12 CPU threads (LANCE_CPU_THREADS).

Settings, as in the blog post's runs: a 24 GiB index cache (Lance's default is 6 GiB; the guide says to raise it
with the index size, and 32 GiB grew the process past 50 GB on the 61 GB machine), a 1 GiB metadata cache,
refine_factor 5 (LanceDB's re-rank on the full vectors, "when recall is insufficient": +0.015 recall for ~2 ms) and
Lance's default query_parallelism (one task per probed partition, -1, was 3.5-6x slower at the same recall).
Temporary files (the index build shuffles through them) go to tmp/lancedb."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.config import DB_DIR, THREADS  # noqa: E402
from common.experiments import drop_page_cache, tmp_dir  # noqa: E402

DB = DB_DIR / 'lancedb'
TABLE = 'passages'
INDEX_CACHE_BYTES = 24 << 30
METADATA_CACHE_BYTES = 1 << 30
REFINE_FACTOR = 5
os.environ.setdefault('LANCE_CPU_THREADS', str(THREADS))  # read when Lance starts its runtime
os.environ['TMPDIR'] = str(tmp_dir('lancedb'))


class LanceDB:
    name, knob = 'lancedb', 'search_effort'
    meta = {'cpu_threads': THREADS, 'index_cache_bytes': INDEX_CACHE_BYTES, 'metadata_cache_bytes': METADATA_CACHE_BYTES,
            'refine_factor': REFINE_FACTOR, 'query_parallelism': 'default'}

    def __init__(self):
        self.db = self.tbl = self.ds = None

    def open(self):
        import lance
        import lancedb
        DB.mkdir(parents=True, exist_ok=True)
        self.db = lancedb.connect(str(DB))
        if TABLE in self.db.table_names():
            self.tbl = self.db.open_table(TABLE)
            self.ds = lance.dataset(str(DB / f'{TABLE}.lance'), session=lance.Session(
                index_cache_size_bytes=INDEX_CACHE_BYTES, metadata_cache_size_bytes=METADATA_CACHE_BYTES))
        return self.db

    def close(self):
        self.db = self.tbl = self.ds = None

    def files(self):
        return [DB]

    def restart_cold(self):
        self.close()
        drop_page_cache(self.files())
        self.open()

    def table_rows(self):
        return self.tbl.count_rows() if self.tbl is not None else None
