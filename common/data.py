"""The dataset on disk: the parquet files from Hugging Face, the random labels, the queries and the ground truth.

A passage's id is its global row position over the parquet files in name order (what the dataset's own top-1,000
lists refer to). `--rows N` means the first N positions."""
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from common.config import DATA_DIR, DIM, N_QUERIES

PASSAGES = DATA_DIR / 'passages_parquet'
QUERIES = DATA_DIR / 'queries_parquet' / 'queries.parquet'
OFFSETS = DATA_DIR / 'file_offsets.json'
LABELS = DATA_DIR / 'labels.npy'


def passage_files():
    return sorted(PASSAGES.glob('msmarco_v2.1_doc_segmented_*.parquet'))


def offsets():
    """{'files': [...], 'rows': [...], 'base': [...]}: the first id of each parquet file (scripts/setup_data.py)."""
    return json.load(open(OFFSETS))


def rows_available():
    return int(sum(offsets()['rows']))


def labels():
    return np.load(LABELS, mmap_mode='r')


def stream_rows(start_id, end_id, batch_rows):
    """(ids int64, labels int16, embeddings float32 n x DIM) in id order for start_id <= id < end_id, in batches of
    batch_rows (the last one shorter). Each file is read a row group at a time, without pre-buffering whole columns."""
    o, lab = offsets(), labels()
    pend_ids, pend_emb, pend = [], [], 0
    for f, base, rows in zip(o['files'], o['base'], o['rows']):
        if base + rows <= start_id or base >= end_id:
            continue
        first = base
        pf = pq.ParquetFile(f, pre_buffer=False, buffer_size=8 << 20)
        for b in pf.iter_batches(batch_size=16_384, columns=['emb']):
            n_b = b.num_rows
            lo, hi = max(start_id, first), min(end_id, first + n_b)
            if lo < hi:
                flat = b.column(0).flatten().to_numpy(zero_copy_only=False)
                emb = flat.astype(np.float32, copy=False).reshape(n_b, DIM)[lo - first:hi - first]
                pend_ids.append(np.arange(lo, hi, dtype=np.int64))
                pend_emb.append(emb)
                pend += hi - lo
                while pend >= batch_rows:
                    ids, emb = np.concatenate(pend_ids), np.concatenate(pend_emb)
                    yield ids[:batch_rows], np.asarray(lab[ids[:batch_rows]]), emb[:batch_rows]
                    pend_ids, pend_emb, pend = [ids[batch_rows:]], [emb[batch_rows:]], pend - batch_rows
            first += n_b
            if first >= end_id:
                break
        if first >= end_id:
            break
    if pend:
        ids, emb = np.concatenate(pend_ids), np.concatenate(pend_emb)
        yield ids, np.asarray(lab[ids]), emb


def arrow_batch(ids, labs, emb):
    """One batch as an Arrow table (id int64, label int16, emb fixed_size_list<float32, DIM>)."""
    return pa.table({'id': pa.array(ids, pa.int64()), 'label': pa.array(np.asarray(labs, dtype=np.int16)),
                     'emb': pa.FixedSizeListArray.from_arrays(pa.array(emb.reshape(-1), pa.float32()), DIM)})


def arrow_batches(start_id, end_id, batch_rows):
    """A RecordBatchReader over stream_rows, for the systems that ingest Arrow streams."""
    batches = (arrow_batch(*b).to_batches()[0] for b in stream_rows(start_id, end_id, batch_rows))
    first = next(batches)
    return pa.RecordBatchReader.from_batches(first.schema, (b for bs in ([first], batches) for b in bs))


def queries(n=N_QUERIES):
    """The first n query embeddings, float32 n x DIM."""
    t = pq.read_table(QUERIES, columns=['emb']).slice(0, n)
    return np.array(t.column('emb').to_pylist(), dtype=np.float32)


def query_top1k(n=N_QUERIES):
    """The dataset's exact 1,000 nearest passages (by cosine similarity) of the first n queries: ids int64 n x 1000."""
    t = pq.read_table(QUERIES, columns=['top1k_offsets']).slice(0, n)
    return np.array(t.column('top1k_offsets').to_pylist(), dtype=np.int64)


def ground_truth_path(rows):
    return DATA_DIR / f'gt_{rows}.npz'


def ground_truth(cls, rows, n=N_QUERIES):
    """The exact top-10 ids per query among the first `rows` passages that pass the class's filter
    (scripts/setup_ground_truth.py)."""
    path = ground_truth_path(rows)
    if not path.exists():
        raise SystemExit(f'{path} is missing: run scripts/setup_ground_truth.py --rows {rows}')
    return np.load(path)[cls][:n]


def has_ground_truth(cls, rows):
    """False for a class scripts/setup_ground_truth.py left out: too few passing rows among the first `rows`."""
    path = ground_truth_path(rows)
    if not path.exists():
        raise SystemExit(f'{path} is missing: run scripts/setup_ground_truth.py --rows {rows}')
    return cls in np.load(path).files


def recall(found, gt):
    """recall@k per query: |found ∩ exact| / k."""
    return np.array([len(set(f) & set(g)) / len(g) for f, g in zip(found, gt)], dtype=np.float32)
