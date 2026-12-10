"""A PostgreSQL 18.7 cluster per system (db/postgres/<system>), each with its own `passages` table, loaded the same
way, and its own index, as in the blog post's runs.

Cluster settings: install/postgresql.conf, rewritten into postgresql.auto.conf at every start. Local connections
only, through a Unix socket in the cluster's directory, as user postgres without a password."""
import os
import re
import subprocess
from pathlib import Path

import numpy as np

from common.config import DB_DIR, DIM, LOAD_BATCH, OPT_DIR, REPO, ROOT, THREADS
from common.data import stream_rows

PG_BIN = Path(os.environ.get('PG_BIN', OPT_DIR / 'postgres' / 'bin'))
PORT = 5433
CONF = REPO / 'install' / 'postgresql.conf'


def cluster_dir(name):
    return DB_DIR / 'postgres' / name


class Cluster:
    def __init__(self, name, extensions=('vector',), session=None):
        self.name, self.extensions, self.session, self.conn = name, extensions, session or {}, None
        self.dir = cluster_dir(name)   # the Unix socket lives here
        self.data = self.dir / 'data'
        self.log = ROOT / 'logs' / f'postgres_{name}.log'

    def initdb(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        subprocess.run([PG_BIN / 'initdb', '-D', self.data, '-A', 'trust', '-U', 'postgres', '--no-locale', '-E', 'UTF8'],
                       check=True, stdout=subprocess.DEVNULL)

    def write_conf(self):
        with open(self.data / 'postgresql.auto.conf', 'w') as f:
            f.write(CONF.read_text())
            f.write(f"\nunix_socket_directories = '{self.dir}'\nport = {PORT}\n")

    def running(self):
        return subprocess.run([PG_BIN / 'pg_ctl', '-D', self.data, 'status'], stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL).returncode == 0

    def start(self):
        if not self.data.exists():
            self.initdb()
        self.write_conf()
        self.log.parent.mkdir(parents=True, exist_ok=True)
        if not self.running():
            subprocess.run([PG_BIN / 'pg_ctl', '-D', self.data, '-l', self.log, '-w', 'start'], check=True,
                           stdout=subprocess.DEVNULL)

    def stop(self):
        subprocess.run([PG_BIN / 'pg_ctl', '-D', self.data, '-m', 'fast', '-w', 'stop'], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)

    def open(self):
        """Starts the postmaster (initdb on the first call) and connects, with the system's extensions and session
        settings."""
        import psycopg
        from pgvector.psycopg import register_vector
        self.start()
        self.conn = psycopg.connect(host=str(self.dir), port=PORT, user='postgres', dbname='postgres', autocommit=True)
        for ext in self.extensions:
            self.conn.execute(f'CREATE EXTENSION IF NOT EXISTS {ext}')
        register_vector(self.conn)
        for k, v in self.session.items():
            self.conn.execute(f"SET {k} = '{v}'")
        return self.conn

    def close(self):
        if self.conn:
            self.conn.close()
            self.conn = None
        self.stop()

    def files(self):
        return [self.data]

    def table_state(self):
        """(rows, status) of `passages`, kept in the table's COMMENT by the scripts that write it (a count(*) would
        scan the whole heap: no B-tree exists). status is 'loaded', 'ingesting' (an ingestion started and did not
        finish) or 'ingested'. (None, None) when the table does not exist."""
        if not self.conn.execute("SELECT to_regclass('passages')").fetchone()[0]:
            return None, None
        comment = self.conn.execute("SELECT obj_description('passages'::regclass, 'pg_class')").fetchone()[0] or ''
        m = re.fullmatch(r'rows=(\d+);status=(\w+)', comment)
        if not m:  # a table loaded some other way: count it once and record the count
            rows = self.conn.execute('SELECT count(*) FROM passages').fetchone()[0]
            self.set_table_state(rows, 'loaded')
            return rows, 'loaded'
        return int(m.group(1)), m.group(2)

    def set_table_state(self, rows, status):
        self.conn.execute(f"COMMENT ON TABLE passages IS 'rows={int(rows)};status={status}'")

    def table_rows(self):
        return self.table_state()[0]


# ---------------------------------------------------------------- the table

def load_table(conn, rows):
    """`passages (id, label, emb vector(1024) STORAGE PLAIN)`: each vector inline in its row, as pg_vectorsearch's
    README recommends (no TOAST). Loaded by one binary COPY stream in id order into a table created in the same
    transaction (wal_level = minimal: nothing is WAL-logged; FREEZE: the rows land frozen and all-visible), then
    VACUUM (ANALYZE). No primary key and no B-tree: the filters are evaluated by the vector index scans."""
    header = b'PGCOPY\n\xff\r\n\x00' + bytes(8)
    conn.autocommit = False
    with conn.cursor() as cur:
        cur.execute('DROP TABLE IF EXISTS passages')
        cur.execute(f'CREATE TABLE passages (id bigint NOT NULL, label smallint NOT NULL, '
                    f'emb vector({DIM}) STORAGE PLAIN NOT NULL)')
        with cur.copy('COPY passages (id, label, emb) FROM STDIN WITH (FORMAT BINARY, FREEZE)') as copy:
            copy.write(header)
            for ids, labs, emb in stream_rows(0, rows, LOAD_BATCH):
                copy.write(copy_rows(ids, labs, emb))
            copy.write((-1).to_bytes(2, 'big', signed=True))
    conn.commit()
    conn.autocommit = True
    conn.execute('VACUUM (ANALYZE) passages')
    conn.execute(f'ALTER TABLE passages SET (parallel_workers = {THREADS})')  # index builds use every core
    conn.execute(f"COMMENT ON TABLE passages IS 'rows={int(rows)};status=loaded'")


def copy_rows(ids, labs, emb):
    """The binary COPY encoding of one batch (id int8, label int2, pgvector vector), built with numpy."""
    n = len(ids)
    rec = np.zeros(n, dtype=[('nf', '>i2'), ('l1', '>i4'), ('id', '>i8'), ('l2', '>i4'), ('lab', '>i2'),
                             ('l3', '>i4'), ('dim', '>i2'), ('unused', '>i2'), ('v', '>f4', (DIM,))])
    rec['nf'], rec['l1'], rec['id'], rec['l2'], rec['lab'] = 3, 8, ids, 2, labs
    rec['l3'], rec['dim'], rec['v'] = 4 + 4 * DIM, DIM, emb
    return rec.tobytes()


def insert_batch(conn, ids, labs, emb):
    """One binary COPY of a batch, committed at once (autocommit): the rows are in every index when it returns."""
    with conn.cursor() as cur:
        with cur.copy('COPY passages (id, label, emb) FROM STDIN WITH (FORMAT BINARY)') as copy:
            copy.write(b'PGCOPY\n\xff\r\n\x00' + bytes(8) + copy_rows(ids, labs, emb)
                       + (-1).to_bytes(2, 'big', signed=True))
