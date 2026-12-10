#!/usr/bin/env python3
"""The exact ground truth of every query class on the first --rows passages: data/gt_<rows>.npz, one
(1,000 queries x 10 ids) array per class (none, range_<pct>, rand_<pct>).

Usage: python scripts/setup_ground_truth.py [--rows N]

The dataset ships each query's exact 1,000 nearest passages by cosine similarity. A query's top 10 under a filter
is the first 10 of that list that pass it (every passage outside the list is farther), whenever at least 10 do; the
other queries get a brute force over the passing rows, all classes in one streamed pass over the parquet files.
At the full 113.5M rows that happens for the selective random-label classes only (minutes to tens of minutes);
on a prefix (--rows) most queries need it, over the prefix only. A self-check recomputes 20 of the list-resolved
queries by brute force and requires them to agree."""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import K, N_QUERIES, argparser  # noqa: E402
from common.data import ground_truth_path, labels, queries, query_top1k, rows_available, stream_rows  # noqa: E402
from common.filters import CLASSES, filter_of, passes  # noqa: E402

CHECK = 20  # list-resolved queries of rand_1.0 recomputed by brute force


def merge(ids, sims, new_ids, new_sims):
    """The K most similar of the current best and a new batch, per query."""
    all_ids, all_sims = np.concatenate([ids, new_ids], 1), np.concatenate([sims, new_sims], 1)
    order = np.argsort(-all_sims, 1)[:, :K]
    return np.take_along_axis(all_ids, order, 1), np.take_along_axis(all_sims, order, 1)


def main():
    a = argparser(__doc__).parse_args()
    rows = a.rows
    assert rows <= rows_available(), f'only {rows_available():,} rows are downloaded (scripts/setup_data.py)'
    lab = labels()
    q, top = queries(N_QUERIES), query_top1k(N_QUERIES)
    qn = (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)
    gt, need, flt_of = {}, {}, {}
    for cls in CLASSES:
        flt = filter_of(cls, rows)
        flt_of[cls] = flt
        g, missing = np.full((len(q), K), -1, dtype=np.int64), []
        for i in range(len(q)):
            cand = top[i][top[i] < rows]
            cand = cand[passes(flt, cand, np.asarray(lab[cand]))]
            if len(cand) >= K:
                g[i] = cand[:K]
            else:
                missing.append(i)
        gt[cls], need[cls] = g, np.array(missing, dtype=np.int64)
        print(json.dumps({'class': cls, 'from_top1k': len(q) - len(missing), 'brute_force': len(missing)}), flush=True)

    # the self-check rides along as one more class
    resolved = np.setdiff1d(np.arange(len(q)), need['rand_1.0'])[:CHECK]
    if len(resolved):
        flt_of['check'], need['check'], gt['check'] = flt_of['rand_1.0'], resolved, gt['rand_1.0'].copy()
    todo = [cls for cls in need if len(need[cls])]
    if todo:
        # the range classes only need the rows below their threshold; a random or unfiltered class needs them all
        scan_end = max(rows if flt_of[c] is None or flt_of[c][0] == 'label' else flt_of[c][1] for c in todo)
        best = {c: (np.full((len(need[c]), K), -1, np.int64), np.full((len(need[c]), K), -np.inf, np.float32))
                for c in todo}
        t0, scanned = time.time(), 0
        for ids, labs, emb in stream_rows(0, scan_end, 65_536):
            sel = np.zeros(len(ids), dtype=bool)
            for c in todo:
                sel |= passes(flt_of[c], ids, labs)
            if sel.any():
                x, xid, xlab = emb[sel], ids[sel], labs[sel]
                x = x / np.linalg.norm(x, axis=1, keepdims=True)
                for c in todo:
                    m = passes(flt_of[c], xid, xlab)
                    if m.any():
                        s = qn[need[c]] @ x[m].T
                        best[c] = merge(*best[c], np.broadcast_to(xid[m], s.shape), s)
            scanned += len(ids)
            if scanned % (65_536 * 64) < 65_536:
                print(json.dumps({'rows_scanned': scanned, 'of': scan_end, 's': round(time.time() - t0)}), flush=True)
        if 'check' in todo:
            agree = np.mean([len(set(x) & set(y)) / K for x, y in zip(gt.pop('check')[need['check']], best['check'][0])])
            print(json.dumps({'self_check_top1k_vs_brute_force': float(agree), 'queries': len(need['check'])}), flush=True)
            assert agree > 0.99, 'the brute force disagrees with the dataset\'s top-1,000 lists'
        for c in todo:
            if c != 'check':
                gt[c][need[c]] = best[c][0]
    done = {}
    for cls in CLASSES:
        if not (gt[cls] >= 0).all():  # a prefix too short for the class: 0.01% of 100,000 rows is under 10
            print(f'{cls}: fewer than {K} rows pass its filter among the first {rows:,}; the class is left out '
                  f'(the search scripts skip it). Use more rows for it.', flush=True)
            continue
        assert (gt[cls] < rows).all(), cls
        assert passes(flt_of[cls], gt[cls].reshape(-1), np.asarray(lab[gt[cls].reshape(-1)])).all(), cls
        done[cls] = gt[cls]
    out = ground_truth_path(rows)
    np.savez(out, **done)
    print(json.dumps({'saved': str(out), 'classes': list(done), 'queries': len(q), 'k': K}), flush=True)


if __name__ == '__main__':
    main()
