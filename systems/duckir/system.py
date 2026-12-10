"""DuckIR: DuckDB 2.0.1 (Python client) with the DuckIR extension, one database file, 12 threads.

Settings, as in the blog post's runs:
  memory_limit          44GB: DuckDB's default (80% of RAM) got the process killed on the shared machine
  checkpoint_threshold  32GB, equal to PostgreSQL's max_wal_size, so neither system checkpoints every few inserts
  disabled_compression_methods  'alp,alprd': the vector column is stored uncompressed
The index: DUCKIR_VSS with 4-bit SAQ-PDX codes (quantization = 'u4', half a byte per dimension), the post's
configuration; create_index.py --quantization u8 builds the 1-byte variant the post also shows.
The extension is the one install/duckir.sh builds (DUCKIR_EXTENSION points elsewhere, or 'community' installs the
community extension: a different, portable binary and version)."""
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.config import DB_DIR, OPT_DIR, THREADS  # noqa: E402
from common.experiments import drop_page_cache, tmp_dir  # noqa: E402

EXTENSION = os.environ.get('DUCKIR_EXTENSION', str(OPT_DIR / 'duckir' / 'duckir.duckdb_extension'))
DB = DB_DIR / 'duckir.duckdb'
MEMORY_LIMIT = '44GB'
CHECKPOINT_THRESHOLD = '32GB'
INDEX = 'idx'
QUANTIZATION = 'u4'


class DuckIR:
    name, knob = 'duckir', 'n_probe'
    SETTINGS = {'threads': THREADS, 'memory_limit': MEMORY_LIMIT, 'checkpoint_threshold': CHECKPOINT_THRESHOLD}

    def __init__(self, db=DB):
        self.db, self.con = Path(db), None

    @property
    def meta(self):
        """The settings, plus the quantization of the index in the database (u4 / u8) when there is one."""
        q = self.index_quantization()
        return {**self.SETTINGS, **({'quantization': q} if q else {})}

    def index_quantization(self):
        row = self.con.execute(f"SELECT sql FROM duckdb_indexes() WHERE index_name = '{INDEX}'").fetchone()
        m = row and re.search(r"quantization\s*=\s*'(\w+)'", row[0])
        return m.group(1) if m else None

    def index_bytes(self):
        """The bytes in use in the database file (the index lives in it, so a build grows this by the index's size;
        the file itself keeps the blocks a dropped index freed)."""
        block, used = self.con.execute('SELECT block_size, used_blocks FROM pragma_database_size()').fetchone()
        return int(block) * int(used)

    def open(self):
        import duckdb
        self.db.parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(str(self.db), config={
            'threads': THREADS, 'memory_limit': MEMORY_LIMIT, 'temp_directory': str(tmp_dir('duckdb')),
            'allow_unsigned_extensions': 'true'})
        if EXTENSION == 'community':
            self.con.execute('INSTALL duckir FROM community')
            self.con.execute('LOAD duckir')
        else:
            self.con.execute(f"LOAD '{EXTENSION}'")
        self.con.execute("SET disabled_compression_methods = 'alp,alprd'")
        self.con.execute(f"SET checkpoint_threshold = '{CHECKPOINT_THRESHOLD}'")
        return self.con

    def close(self):
        if self.con:
            self.con.close()
            self.con = None

    def files(self):
        return [self.db, Path(str(self.db) + '.wal')]

    def restart_cold(self):
        self.close()
        drop_page_cache(self.files())
        self.open()

    def table_rows(self):
        return self.con.execute('SELECT count(*) FROM passages').fetchone()[0]


def add_db_arg(parser):
    parser.add_argument('--db', default=str(DB), help=f'the DuckDB database file (default: {DB})')
    return parser
