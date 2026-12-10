#!/usr/bin/env python3
"""Download the dataset from Hugging Face and prepare the random labels.

Usage: python scripts/setup_data.py [--files 60]

Writes under the data directory (DATA_DIR, default data/):
  passages_parquet/msmarco_v2.1_doc_segmented_<00..59>.parquet
      the 113,520,750 MS MARCO v2.1 passages embedded with Cohere embed-english-v3 (1024 float32 each): 60 parquet
      files, 246 GB on disk, kept exactly as downloaded. A passage's id is its row position over the files in name
      order. --rows N (or --files K) downloads only the files that hold the first N passages, for a run on a prefix.
  queries_parquet/queries.parquet
      the 1,677 test queries, each with its exact 1,000 nearest passages (top1k_offsets) by cosine similarity.
  file_offsets.json   the first id of every downloaded file.
  labels.npy          one int16 label per passage: rng(42).permutation(113,520,750) % 10000, so that `label < t`
                      passes exactly t / 10,000 of the rows, scattered uniformly (the random-label filters).
The download resumes where it stopped. Source: https://huggingface.co/datasets/Cohere/msmarco-v2.1-embed-english-v3
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import DATA_DIR, HF_REPO, N_FULL  # noqa: E402
from common.data import LABELS, OFFSETS, passage_files  # noqa: E402

N_FILES = 60


def download(files, rows=None):
    """The queries, then the passage files in order: all `files` of them, or until `rows` passages are in."""
    from huggingface_hub import snapshot_download
    fetch = lambda patterns: snapshot_download(repo_id=HF_REPO, repo_type='dataset', local_dir=str(DATA_DIR),
                                               allow_patterns=patterns, max_workers=8)
    print(f'Downloading from {HF_REPO} into {DATA_DIR} ...', flush=True)
    fetch(['queries_parquet/queries.parquet'])
    have = 0
    for i in range(files):
        name = f'passages_parquet/msmarco_v2.1_doc_segmented_{i:02d}.parquet'
        fetch([name])
        have += pq.ParquetFile(DATA_DIR / name).metadata.num_rows
        print(f'  {name}: {have:,} passages so far', flush=True)
        if rows and have >= rows:
            break


def write_offsets():
    files = passage_files()
    rows = [pq.ParquetFile(f).metadata.num_rows for f in files]
    base = np.concatenate([[0], np.cumsum(rows)[:-1]]).tolist()
    json.dump({'files': [str(f) for f in files], 'rows': rows, 'base': base}, open(OFFSETS, 'w'))
    print(f'{len(files)} files, {sum(rows):,} passages (file_offsets.json)', flush=True)
    return sum(rows)


def write_labels():
    if LABELS.exists():
        return
    labels = (np.random.default_rng(42).permutation(N_FULL) % 10000).astype(np.int16)
    np.save(LABELS, labels)
    print(f'labels.npy: {len(labels):,} labels, {(labels < 1).sum():,} of them < 1 (0.01%)', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--files', type=int, default=N_FILES, help=f'passage files to download, of {N_FILES} (default: all)')
    p.add_argument('--rows', type=int, default=None,
                   help='stop once this many passages are downloaded (for a run on the first N rows)')
    a = p.parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    download(a.files, a.rows)
    write_offsets()
    write_labels()


if __name__ == '__main__':
    main()
