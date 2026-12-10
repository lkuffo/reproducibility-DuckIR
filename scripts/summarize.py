#!/usr/bin/env python3
"""Summarize a run: the headline numbers of the blog post as tables, and the CSVs its interactive plots read.

Usage: python scripts/summarize.py

Reads results/runs.jsonl (one line per run) and the per-query / per-batch traces next to it. Writes, in results/:
  index-creation.csv      one row per system: the seconds of its index build on the full table (run build_full)
  ingestion-summary.csv   one row per ingestion run: rows inserted, total seconds, rows per second
  ingestion-timeline.csv  rows inserted per 30-second window of each ingestion run, from its per-batch trace
  search-sweeps.csv       one row per (system, index, filter, selectivity, pass, knob value): recall and latency.
                          `index` is scratch (experiment search) or incremental_5050; `pass` is cold, warm or
                          cold_skip100: the cold pass with its first 100 queries dropped as warm-up, recomputed from
                          the per-query trace (what the blog post's search plots show).
When a point was run more than once, the latest run wins. --rows picks the dataset size to summarize (default: the
largest one in runs.jsonl); the search and build records carry it as dataset_rows."""
import argparse
import csv
import json
import math
import sys
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import K, RESULTS_DIR  # noqa: E402
from common.filters import CLASSES  # noqa: E402
from common.results import RUNS  # noqa: E402

WINDOW_S = 30
SKIP_QUERIES = 100
SETTING = 'no_cap'
SYSTEMS = OrderedDict([('duckir', 'DuckIR'), ('duckir_u4', 'DuckIR'), ('lancedb', 'LanceDB'),
                       ('pg_vectorsearch', 'pg_vectorsearch'), ('pgvector', 'pgvector')])


def source_of(r):
    """The system id the CSVs carry: the post's plots name DuckIR's u8 runs `duckir` and its u4 runs `duckir_u4`."""
    if r['system'] == 'duckir' and r.get('quantization') == 'u4':
        return 'duckir_u4'
    return r['system']
SWEEP_INDEX = {'search': 'scratch', 'incremental_5050': 'incremental_5050'}
TARGET_RECALL = 0.95


def knob_sort_key(value):
    """Knob values are numbers, except pgvector's '<probes>x<rerank depth>'."""
    return tuple(float(v) for v in str(value).split('x'))


def parse_cls(cls):
    if cls == 'none':
        return 'none', None
    kind, pct = cls.split('_')
    return {'range': 'range', 'rand': 'random'}[kind], float(pct)


def write_csv(name, rows):
    path = RESULTS_DIR / name
    if not rows:
        print(f'{name}: nothing to write')
        return
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f'wrote {len(rows)} rows -> {path}')


def latest(runs, key):
    out = {}
    for r in runs:
        k = key(r)
        if k is not None and (k not in out or out[k]['started'] <= r['started']):
            out[k] = r
    return out


# ---------------------------------------------------------------- index creation

def digest_builds(runs):
    builds = latest(runs, lambda r: source_of(r) if r['experiment'] == 'build' and r['name'] == 'build_full' else None)
    rows = [{'source': s, 'system': SYSTEMS.get(s, s), 'rows': r['rows'], 'build_s': f"{r['build_s']:.1f}",
             'build_min': f"{r['build_s'] / 60:.2f}", 'index_gb': f"{r['index_bytes'] / 1e9:.1f}" if r.get('index_bytes') else '',
             'started': r['started']} for s, r in builds.items()]
    write_csv('index-creation.csv', rows)
    print('\nIndex creation (full table)')
    for r in rows:
        print(f"  {r['system']:16} {float(r['build_min']):7.1f} min   ({r['rows']:,} rows, {r['source']}"
              + (f", {r['index_gb']} GB index)" if r['index_gb'] else ')'))


# ---------------------------------------------------------------- ingestion

def digest_ingestion(runs, con):
    inserts = latest(runs, lambda r: (source_of(r), r['experiment'])
                     if r['name'] == 'insert' and r['experiment'].startswith('incremental') else None)
    summary, timeline = [], []
    for (system, experiment), r in inserts.items():
        trace = r['trace']
        base = {'source': system, 'system': SYSTEMS.get(system, system), 'setting': SETTING, 'experiment': experiment}
        total_s = r['total_s']
        summary.append({**base, 'rows': r['rows'], 'batch_rows': r['batch_rows'], 'total_s': f'{total_s:.1f}',
                        'rows_per_s': f"{r['rows'] / total_s:.1f}", 'started': r['started']})
        if not trace or not Path(trace).exists():
            print(f'  no trace for {system}/{experiment}: no timeline')
            continue
        per_window = dict(con.sql(f"SELECT CAST(floor(t / {WINDOW_S}) AS BIGINT) AS w, sum(rows) "
                                  f"FROM read_parquet('{trace}') GROUP BY w").fetchall())
        for w in range(math.ceil(total_s / WINDOW_S)):
            timeline.append({**base, 't_end_s': min((w + 1) * WINDOW_S, round(total_s, 1)),
                             'rows': int(per_window.get(w, 0))})
    write_csv('ingestion-summary.csv', summary)
    write_csv('ingestion-timeline.csv', timeline)
    print('\nIngestion (50% built, then the other 50% inserted in 10,000-row batches)')
    for r in summary:
        print(f"  {r['system']:16} {r['rows']:>12,} rows in {float(r['total_s']) / 60:6.1f} min = "
              f"{float(r['rows_per_s']):8.0f} rows/s   ({r['experiment']})")


# ---------------------------------------------------------------- search

def skip_of(row):
    """The warm-up prefix dropped from a cold pass: 100 of the 1,000 queries; a tenth of a shorter run."""
    return SKIP_QUERIES if row['queries'] >= 10 * SKIP_QUERIES else row['queries'] // 10


def trimmed_cold_rows(rows, con):
    """For every cold pass, a cold_skip100 row recomputed from its trace without the first SKIP_QUERIES queries."""
    extra = {}
    for key, row in rows.items():
        if row['pass'] != 'cold':
            continue
        trace = row['_trace']
        if not trace or not Path(trace).exists():
            continue
        n, rec, mean, p50, p90, p99, short = con.sql(f"""
            SELECT count(*), avg(recall), avg(latency_us) / 1000, quantile_cont(latency_us, 0.5) / 1000,
                   quantile_cont(latency_us, 0.9) / 1000, quantile_cont(latency_us, 0.99) / 1000,
                   sum(CASE WHEN returned < {K} THEN 1 ELSE 0 END)
            FROM read_parquet('{trace}') WHERE query >= {skip_of(row)}""").fetchall()[0]
        if not n:
            continue
        new = dict(row)
        new.update({'pass': 'cold_skip100', 'recall': f'{rec:.4f}', 'mean_ms': f'{mean:.3f}', 'p50_ms': f'{p50:.3f}',
                    'p90_ms': f'{p90:.3f}', 'p99_ms': f'{p99:.3f}', 'queries': n, 'short_results': int(short or 0)})
        extra[key[:-2] + ('cold_skip100',) + key[-1:]] = new
    return extra


def digest_search(runs, con):
    rows = OrderedDict()
    for r in runs:
        if r.get('pass_') not in ('cold', 'warm') or not r.get('cls') or r['experiment'] not in SWEEP_INDEX:
            continue
        filt, pct = parse_cls(r['cls'])
        source = source_of(r)
        key = (source, r['experiment'], filt, pct, r['pass_'], r['knob_value'])
        if key in rows and rows[key]['started'] > r['started']:
            continue
        rows[key] = {
            'source': source, 'system': SYSTEMS.get(source, source), 'setting': SETTING,
            'index': SWEEP_INDEX[r['experiment']], 'filter': filt,
            'selectivity_pct': '' if pct is None else f'{pct:g}', 'pass': r['pass_'], 'knob': r['knob'],
            'knob_value': r['knob_value'], 'recall': f"{r['recall']:.4f}", 'mean_ms': f"{r['mean_ms']:.3f}",
            'p50_ms': f"{r['p50_ms']:.3f}", 'p90_ms': f"{r['p90_ms']:.3f}", 'p99_ms': f"{r['p99_ms']:.3f}",
            'queries': r['queries_done'], 'short_results': r.get('short_results', 0), 'dataset_rows': r['dataset_rows'],
            'started': r['started'], '_trace': r['trace'],
        }
    rows.update(trimmed_cold_rows(rows, con))
    for row in rows.values():
        row.pop('_trace', None)
    out = sorted(rows.values(), key=lambda x: (x['source'], x['index'], x['filter'], float(x['selectivity_pct'] or 0),
                                               x['pass'], knob_sort_key(x['knob_value'])))
    write_csv('search-sweeps.csv', out)
    print(f'\nSearch: cold pass, first {SKIP_QUERIES} queries dropped; the cheapest knob value reaching recall@{K} '
          f'>= {TARGET_RECALL} (mean latency), or the best recall reached')
    for index in ('scratch', 'incremental_5050'):
        for cls in CLASSES:
            filt, pct = parse_cls(cls)
            if index == 'incremental_5050' and cls != 'none':
                continue
            cells = []
            for source, name in SYSTEMS.items():
                name = f'{name} ({source[7:]})' if source.startswith('duckir_') else name
                pts = [r for r in out if r['source'] == source and r['index'] == index and r['filter'] == filt
                       and r['selectivity_pct'] == ('' if pct is None else f'{pct:g}') and r['pass'] == 'cold_skip100']
                if not pts:
                    continue
                good = [r for r in pts if float(r['recall']) >= TARGET_RECALL]
                r = min(good, key=lambda r: float(r['mean_ms'])) if good else max(pts, key=lambda r: float(r['recall']))
                cells.append(f"{name} {r['knob']}={r['knob_value']}: {float(r['recall']):.3f} @ {float(r['mean_ms']):.0f} ms"
                             + ('' if good else ' (best)'))
            if cells:
                print(f"  {index:17} {cls:10} " + ' | '.join(cells))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--rows', type=int, default=None, help='the dataset size to summarize (default: the largest run)')
    a = p.parse_args()
    if not RUNS.exists():
        raise SystemExit(f'{RUNS} not found: nothing has run yet')
    import duckdb
    con = duckdb.connect()
    runs = [json.loads(line) for line in open(RUNS) if line.strip()]
    sizes = sorted({r['dataset_rows'] for r in runs if 'dataset_rows' in r})
    rows = a.rows or (sizes[-1] if sizes else None)
    runs = [r for r in runs if r.get('dataset_rows') == rows]
    print(f'dataset: the first {rows:,} passages' + (f' (also in runs.jsonl: {sizes})' if len(sizes) > 1 else ''))
    digest_builds(runs)
    digest_ingestion(runs, con)
    digest_search(runs, con)


if __name__ == '__main__':
    main()
