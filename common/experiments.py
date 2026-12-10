"""The experiment loops every system runs through: a timed index build, the ingestion loop and the search sweeps.

A system script hands these functions a small object (see systems/<system>/system.py and search.py):
  open() / close()           connect to the system (PostgreSQL: start the postmaster too)
  files()                    the files a cold pass evicts from the page cache
  restart_cold()             close, evict the files, open again
  set_knob(value)            the system's search knob (n_probe, nprobe, probes x re-rank depth, search_effort)
  query(q, flt) -> ids       one search: the K nearest ids of query vector q under the filter (column, threshold)
  explain(q, flt) -> str     the query's plan, recorded with the run
and the attributes name (the system id), knob (the knob's name) and meta (settings worth recording).
"""
import os
import time

import numpy as np

from common.config import K, N_QUERIES, TMP_DIR
from common.data import ground_truth, labels, queries, recall, stream_rows
from common.filters import filter_of
from common.results import Run


def drop_page_cache(paths):
    """Evicts the files (or every file under the directories) from the OS page cache, without root: the cold passes.
    posix_fadvise(DONTNEED) drops the clean pages of each file; the systems' own caches go with their restart."""
    if not hasattr(os, 'posix_fadvise'):  # Linux only; elsewhere a cold pass is just a restart
        if not getattr(drop_page_cache, 'warned', False):
            print('warning: posix_fadvise is unavailable on this OS, the page cache is not evicted', flush=True)
            drop_page_cache.warned = True
        return
    for p in map(str, paths):
        files = [os.path.join(d, f) for d, _, fs in os.walk(p) for f in fs] if os.path.isdir(p) else [p]
        for f in files:
            try:
                fd = os.open(f, os.O_RDONLY)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                os.close(fd)
            except OSError:
                pass


# ---------------------------------------------------------------- index creation

def timed_build(system, name, build, rows, after=None, **meta):
    """Runs build() (the system's CREATE INDEX) and records its seconds as experiment `build`, plus what after()
    reports once it is done (the index's size in bytes, index_bytes)."""
    run = Run(system, 'build', name, rows=rows, **meta)
    t0 = time.perf_counter()
    build()
    build_s = time.perf_counter() - t0
    return run.finish(build_s=build_s, **(after() if after else {}))


# ---------------------------------------------------------------- ingestion

def ingest(system, start, end, batch_rows, insert, make_indexed, checkpoint, index_every=1,
           experiment='incremental_5050', **meta):
    """Inserts ids start <= id < end in batches of batch_rows from one writer. Each batch records its insert seconds
    and, every index_every batches, the seconds until the new rows are in the index (make_indexed: DuckIR's
    duckir_vss_sync_index, LanceDB's optimize(); nothing for PostgreSQL, where the commit maintains the index).
    make_indexed() runs once more at the end, and the final checkpoint is timed apart."""
    run = Run(system, experiment, 'insert', first_id=start, rows=end - start, batch_rows=batch_rows,
              index_every=index_every, **meta)
    report = max(1, 500_000 // batch_rows)
    t_all = time.perf_counter()
    for n, (ids, labs, emb) in enumerate(stream_rows(start, end, batch_rows), 1):
        t0 = time.perf_counter()
        insert(ids, labs, emb)
        insert_s = time.perf_counter() - t0
        index_s = 0.0
        if n % index_every == 0:
            t0 = time.perf_counter()
            make_indexed()
            index_s = time.perf_counter() - t0
        run.add(batch=n, first_id=int(ids[0]), rows=len(ids), insert_s=insert_s, index_s=index_s,
                t=time.perf_counter() - t_all)
        if n % report == 0:
            run.flush()  # outside the timed calls
            print(f'  batch {n}: {n * batch_rows:,} rows in {time.perf_counter() - t_all:.0f} s', flush=True)
    t0 = time.perf_counter()
    make_indexed()
    final_index_s, total_s = time.perf_counter() - t0, time.perf_counter() - t_all
    t0 = time.perf_counter()
    checkpoint()
    return run.finish(final_index_s=final_index_s, total_s=total_s, final_checkpoint_s=time.perf_counter() - t0)


# ---------------------------------------------------------------- search

def violations(ids, flt):
    """Returned ids that fail the query's filter (must be 0)."""
    if not flt or not len(ids):
        return 0
    ids = np.asarray(ids, dtype=np.int64)
    vals = ids if flt[0] == 'id' else np.asarray(labels()[ids])
    return int((vals >= flt[1]).sum())


def run_queries(s, cls, knob_value, pass_name, experiment, qs, gt, rows, budget_s=0):
    """All queries at one knob value, one after the other from one client. Latency is the wall time of query() per
    call. With a budget, the pass stops after budget_s seconds and keeps the queries it completed."""
    flt = filter_of(cls, rows)
    s.set_knob(knob_value)
    run = Run(s.name, experiment, f'{cls}_{s.knob}{knob_value}_{pass_name}', rows=rows, dataset_rows=rows, cls=cls,
              knob=s.knob, knob_value=str(knob_value), pass_=pass_name, queries=len(qs), **s.meta)
    lat, found = [], []
    t_pass = time.perf_counter()
    for q in qs:
        if budget_s and time.perf_counter() - t_pass > budget_s:
            break
        t0 = time.perf_counter()
        ids = s.query(q, flt)
        lat.append((time.perf_counter() - t0) * 1e6)
        found.append(ids)
    run.meta['plan'] = s.explain(qs[0], flt)  # after the timed queries: EXPLAIN may load the index on a cold pass
    gt = gt[:len(found)]
    rec = recall(found, gt)
    bad = [violations(f, flt) for f in found]
    for i in range(len(found)):
        run.add(query=i, latency_us=int(lat[i]), recall=float(rec[i]), returned=len(found[i]), violations=bad[i])
    ms = np.array(lat) / 1e3
    return run.finish(recall=float(rec.mean()), mean_ms=float(ms.mean()), p50_ms=float(np.percentile(ms, 50)),
                      p90_ms=float(np.percentile(ms, 90)), p99_ms=float(np.percentile(ms, 99)),
                      short_results=int(sum(len(f) < K for f in found)), violations=int(sum(bad)),
                      queries_done=len(found), truncated=len(found) < len(qs))


def sweep(s, cls, values, rows, passes=('cold', 'warm'), experiment='search', budget_s=0, n_queries=N_QUERIES):
    """Each knob value (in ascending cost) in every pass. A cold pass first restarts the system and evicts its files
    from the page cache; the warm pass follows right after. With a budget, the class stops after the first knob value
    whose pass hit it: the larger values cost more."""
    qs, gt = queries(n_queries), ground_truth(cls, rows, n_queries)
    for value in values:
        truncated = False
        for pass_name in passes:
            if pass_name == 'cold':
                s.restart_cold()
            truncated |= run_queries(s, cls, value, pass_name, experiment, qs, gt, rows, budget_s)['truncated']
        if truncated:
            print(f'pass budget of {budget_s:.0f} s reached at {s.knob}={value}: skipping the larger values', flush=True)
            return


def parse_knobs(text, cast=float):
    return [cast(v) for v in text.split(',')]


def add_search_args(parser, grid, passes='cold,warm', budget=0):
    parser.add_argument('--knobs', default=grid,
                        help=f'knob values to sweep, in ascending cost (default: {grid or "each class has its grid"})')
    parser.add_argument('--passes', default=passes, help=f'cold, warm or both (default: {passes})')
    parser.add_argument('--experiment', default='search',
                        help='how the run is labelled: search (the index built from scratch) or incremental_5050')
    parser.add_argument('--budget', type=float, default=budget,
                        help=f'seconds after which a pass stops (0 = never; default: {budget})')
    parser.add_argument('--queries', type=int, default=N_QUERIES, help=f'queries per pass (default: {N_QUERIES})')
    return parser


def tmp_dir(name):
    d = TMP_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    return d
