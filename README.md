# reproducibility-DuckIR

Code to reproduce the benchmarks of the blog post [DuckIR: A Happy Marriage for Vector Search and DuckDB](https://www.lkuffo.com/duckir-vector-search-duckdb/).

## Summary

- **Data**: 113,520,750 MS MARCO v2.1 passages embedded with Cohere embed-english-v3 (1024 dimensions, cosine), and the first 1,000 of its test queries. Available at [Hugging Face](https://huggingface.co/datasets/Cohere/msmarco-v2.1-embed-english-v3): 246 GB of parquet files.
- **Systems**:
   - [DuckIR](https://github.com/cwida/DuckIR) (DuckDB 2.0.1)
   - [pg_vectorsearch](https://github.com/timescale/pg_vectorsearch) v0.2.0 (PostgreSQL 18.7)
   - [pgvector](https://github.com/pgvector/pgvector) 0.8.7 (PostgreSQL 18.7)
   - [LanceDB](https://github.com/lancedb/lancedb) 0.42.1 (Lance 15.0.0), the open-source embedded version
- **Experiments**, each a standalone script per system under `systems/<system>/`:
  1. **Index creation** on the loaded table (`create_index.py`).
  2. **Incremental Ingestion**: the index built on the first 50% of the rows, then the other 50% inserted in batches of 10,000 (`ingest.py`).
  3. **Search with relational filters**: a RANGE filter (`id < x`) and a RANDOM-label filter (`label < t`), each with 0.01%, 0.1%, 1% and 10% of the rows passing (`filtered_search.py`).
  4. **Search without filters**: on the index built from scratch and on the one that grew by incremental ingestion (`search.py`).
- **Metrics recorded**: 
  - **Build and insertions**: Build time in seconds. Seconds per insert batch and per index update.
  - **Per query**: latency and recall@10 against the exact top 10, at every value of each system's search knob. Cold pass (the system restarted and its files evicted from the page cache) followed by an optional warm pass.

## How we measure

- **Queries**: the first 1,000 of the dataset's 1,677 test queries, top 10 by cosine distance, **one client** sending them one at a time. Latency is the client's wall time per call. Recall@10 is against the exact top 10 among the rows that pass the filter.
- **Passes**: every value of the search effort knob runs the 1,000 queries twice. The cold pass first restarts the system and evicts its files from the page cache.
  - **The plots in the blog post** show the cold pass with its first 100 queries dropped as warm-up (`cold_skip100` in `search-sweeps.csv`). This is meant to be representative of a running workload the system has not seen before.
- **Filters**:
  - **RANGE**: `range_<pct>` is `id < round(N * pct / 100)`, the first pct% of the rows in insertion order (contiguous).
  - **RANDOM**: `rand_<pct>` is `label < t` with t = 1, 10, 100, 1000 (scattered).
- **Index creation**: the seconds of the `CREATE INDEX` plus DuckDB's `CHECKPOINT`, plus Lance's two B-trees (as recommended [in their docs](https://docs.lancedb.com/indexing/scalar-index)).
  - It **DOES NOT** include the time to load the vectors into the DuckDB/PostgreSQL/Lance table.
- **Incremental Ingestion**: one writer, 10,000 rows per batch, in id order. The reported throughput is rows inserted over the whole wall time, index work included. Work per batch: the insert, then the step that puts the rows in the index:
  - nothing for PostgreSQL
  - Lance: `optimize()` every 50 batches (500K rows).
  - DuckIR: `duckir_vss_sync_index`. **NOTE**: DuckIR's index is never stale for searches. It automatically puts the vectors in the index when a search query arrives.

- **Specific Settings**: `systems/<system>/system.py` and `install/postgresql.conf` carry every setting; DuckDB's `checkpoint_threshold` equals PostgreSQL's `max_wal_size` (32 GB) so neither checkpoints every few batches.


## Quick start
```sh
./run_all.sh
```
- Downloads the dataset
- Computes the ground truth
- Runs every experiment on every system
- Writes the tables and the CSVs of the post's plots.

Each step logs to `logs/<rows>/`. If interrupted, run it again (finished steps are skipped). An interrupted *incremental ingestion* is the exception because it cannot resume halfway: delete its system's `load_half` and `build_half` markers under `state/<rows>/` and the half table is loaded again.

**Run only some systems**: `SYSTEMS="duckir lancedb" ./run_all.sh`    
**Run only on a subset of rows**: `ROWS=1000000 ./run_all.sh`

## You need to install the software first
```sh
uv sync                 # the Python environment: duckdb 2.0.1, lancedb 0.42.1, pylance 15.0.0, psycopg 3, ...
./install/duckir.sh     # DuckIR, built from source at the benchmarked commit
./install/postgres.sh   # PostgreSQL 18.7 with pgvector 0.8.7 and pg_vectorsearch 0.2.0, built from source
```

## Requirements
- Linux x86_64 with [uv](https://docs.astral.sh/uv/) and Python 3.11+; git, cmake, ninja, gcc/g++ (C++17), flex, bison, zlib, pkg-config and OpenBLAS headers (`libopenblas-dev`) for the builds.
- **Benchmark settings**: they assume 12 cores and 64 GiB of RAM. The systems' memory settings are sized for that (DuckDB `memory_limit` 44 GB, PostgreSQL `shared_buffers` 15 GB, Lance's index cache 24 GiB; see `systems/*/system.py` and `install/postgresql.conf`).
- **Disk**: 246 GB for the data, plus the largest system at a time:
  - ~0.55 TB for DuckIR (a 465 GB database and a 77 GB index)
  - ~1 TB for each PostgreSQL system (a 930 GB table with the vectors stored inline, its index of 35 GB for pg_vectorsearch or 17 GB for pgvector, 32 GB of WAL)
  - ~0.7 TB for LanceDB (465 GB of data and a 71 GB index, with up to two more copies of the index while `optimize()` rewrites it)

The post's numbers come from a Ryzen 9 7900 (12 cores, Zen 4), 64 GiB of RAM and one NVMe disk, on Ubuntu 24.04.

## Step by step

### 1. Software
```sh
uv sync
./install/duckir.sh
./install/postgres.sh
```
- **`install/duckir.sh`** builds DuckIR at commit `58b2985` (what the post ran), against DuckDB v2.0.1. It compiles DuckDB itself (about 10 minutes on 12 cores). The easy alternative is the [community extension](https://duckdb.org/community_extensions/extensions/duckir): run the DuckIR scripts with `DUCKIR_EXTENSION=community` and skip the build, knowing it is a different binary from the one used in the blog post.

- **`install/postgres.sh`** builds PostgreSQL 18.7 into `opt/postgres`, then pgvector v0.8.7 and pg_vectorsearch v0.2.0 (both with `-march=native`, pg_vectorsearch with BLAS). `PG_BIN=/path/to/bin` points the scripts at another installation of the same versions.

### 2. Data
```sh
uv run scripts/setup_data.py                      # the 60 parquet files and the queries (246 GB), the labels
uv run scripts/setup_ground_truth.py              # data/gt_113520750.npz
```
- **`setup_data.py`** keeps the dataset as downloaded under `data/`; a passage's id is its row position over the files in name order. It also writes `labels.npy`: an int16 label per passage, `rng(42).permutation(N) % 10000`, so that `label < t` passes exactly t / 10,000 of the rows, scattered uniformly. `--rows N` downloads only the files that hold the first N passages (1.9M per file), for a run on a prefix.

- **`setup_ground_truth.py --rows N`** writes the exact top 10 of every query for each of the nine query classes among the first N passages (default: all). The dataset ships each query's exact 1,000 nearest passages; a class's answer is the first 10 of them that pass its filter whenever 10 do, and a brute force over the passing rows otherwise.

### 3. Running an experiment
Every script is standalone, takes `--rows N` (the first N passages, default all) and `--help`, and expects the table (or the index) of the previous step. The order `run_all.sh` uses per system:

| Step | Script | What it does |
|---|---|---|
| 1 | `load_table.py --rows N/2` | loads the first half of the rows |
| 2 | `create_index.py --rows N --tag 50pct` | builds the index on that half |
| 3 | `ingest.py --rows N --from N/2` | the **incremental ingestion experiment**: inserts the other half |
| 4 | `search.py --rows N --experiment incremental_5050` | the unfiltered sweep on the index that grew |
| 5 | `create_index.py --rows N --tag full` | the **index-creation experiment**: the index again, from scratch, on every row (`--vacuum` first for PostgreSQL) |
| 6 | `search.py --rows N` | the **unfiltered search experiment** |
| 7 | `filtered_search.py --rows N` | the **filtered search experiment**, the eight classes |

- pgvector runs the same seven steps on its own PostgreSQL cluster (`db/postgres/pgvector`, loaded like pg_vectorsearch's). Its `filtered_search.py` covers the 10% classes only: at 1% every query went beyond 10 s in the post's runs, so the 1% classes were stopped and the more selective ones were not run.

- Step 5 builds the scratch index on the table the incremental ingestion grew (vacuumed, for PostgreSQL). `FRESH=1 ./run_all.sh` loads the full table again before it instead, at the cost of one more load per system.

### 4. Results and plots
```sh
uv run scripts/summarize.py
```
Every run appends a line to `results/runs.jsonl` (its settings and summary numbers) and writes a parquet trace (per query: latency, recall, rows returned; per insert batch: insert and index seconds) under `results/traces/`. `summarize.py` prints the headline tables and writes the CSVs the post's interactive plots read: `index-creation.csv`, `ingestion-summary.csv`, `ingestion-timeline.csv` and `search-sweeps.csv`. The plots themselves are under `plots/` and read `../results/`: serve the repository and open them (with `BENCH_ROOT` elsewhere, first `ln -s $BENCH_ROOT/results results`).

```sh
python3 -m http.server 8000     # then http://localhost:8000/plots/filtered-search.html, and the other three
```

## Configurations per system

| | DuckIR | pg_vectorsearch | pgvector | LanceDB |
|---|---|---|---|---|
| Index | `DUCKIR_VSS (emb) WITH (metric = 'cosine', quantization = 'u4', seed = 42)`: one local IVF per row group, 4-bit SAQ-PDX codes (`--quantization u8` for the 1-byte variant) | `prism (emb vec32_cosine_ops) WITH (nlist = 0)`: global IVF, 1-bit RaBitQ, default rerank | `ivfflat ((binary_quantize(emb)::bit(1024)) bit_hamming_ops) WITH (lists = sqrt(N))`, rerank 200 | `IVF_RQ`, `num_partitions = sqrt(N)`, `num_bits = 5`, `sample_rate = 256`; B-trees on `id` and `label` |
| Search knob | `duckir_vss_n_probe` | `prism.nprobe` | `ivfflat.probes` x rerank depth | `search_effort` (`refine_factor` 5) |
| Filters | pushed into the scan | post-filtering | `iterative_scan = relaxed_order` | `prefilter=True` with the B-trees |
| Incremental Ingestion | `INSERT` + `duckir_vss_sync_index` per batch | `COPY` per batch, indexed at commit | `COPY` per batch, indexed at commit | `add()` per batch, `optimize()` every 500,000 rows |

The search knob grids are the ones the post swept (at the top of each `search.py` and `filtered_search.py`); `--knobs` and `--classes` change them. A pass (1,000 queries at one knob value) is capped at 20 minutes for pg_vectorsearch (`--budget`), whose selective filtered sweeps would otherwise run for hours. The other systems ran uncapped. 

**Parallelism**: We used each system's default parallelism on every operation (build, insert and search).


### Things we tried that did not help the systems
- **Lance's independent segment models** (in the same spirit as DuckIR's local indexes): slower queries.
- **B-trees on the filter columns for pg_vectorsearch**: at 0.01% and 0.1% the planner switches to an exact scan of the passing rows. At 1% it keeps the vector index and nothing changes.
- **`TOAST` storage for the PostgreSQL table** (the default): a smaller table (634 vs 930 GB) but slower queries.

## Have we been unfair?
Please reach out to us: lxkr@cwi.nl, [lkuffo on LinkedIn](www.linkedin.com/in/lkuffo).

## License
MIT.
