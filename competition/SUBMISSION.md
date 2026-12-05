# Submission

## Track

- Track: `opt-mistral`
- Model: `mistralai/Mistral-Small-4-119B-2603`
- Category (optimization tracks): `tokenization`
- Reference row (optimization tracks): `mistral-small-4-tokenization-cpu16`
- Best-use tracks: `modal`
- Team lead: `@luckeyfaraday`
- Branch of the public fork that holds the final code: `opt-mistral-data`

## What changed and why

Halo's raw-text offline preparation previously tokenized rows one-by-one in Python through `datasets.Dataset.map` followed by a separate `coordinated_filter` pass, converted Arrow columns to Python lists inside TRL's `_pack_bfd`, and materialized an intermediate Arrow cache when reading local Parquet files. Across three modules (`halo/data/preprocessed/tokenization.py`, `halo/data/pipeline/coordinated_map.py`, and `halo/data/sources/loading.py`), we:

1. **Single-pass Rust batch tokenization with fork + `/dev/shm` mmap IPC (`tokenization.py`)**: encode raw text in 256-row chunks via `backend_tokenizer.encode_batch_fast`, drop empty/non-string rows inline (eliminating the separate filter pass), store token IDs as `int32` when `len(tokenizer) <= INT32_MAX`, and transfer chunk results from forked workers back to the parent via zero-copy `pyarrow.memory_map` over `/dev/shm`.
2. **Direct NumPy/Arrow BFD packing (`coordinated_map.py`)**: replace Python list-of-lists shuffling in `_pack_bfd(..., "truncate")` with `_pack_bfd_truncate` operating directly on Arrow offsets and NumPy slices, and parallelize scratch-dir packing with forked workers over `/dev/shm` mmap IPC.
3. **Direct local Parquet loading (`loading.py`)**: load local `.parquet` files up to 1 GiB directly with `pyarrow.parquet.read_table`, avoiding an intermediate `datasets` Arrow cache write on cold runs.

Every change is model-agnostic, adds no new dependencies, and preserves bit-for-bit identical `input_ids`, `seq_lengths`, `content_sha256`, and `batch_digests`.

## Result

Measured with `scripts/benchmarks/reference/compare.py run` against `bbf5821241d16218737b36fe9dba915892a99ee0` on Modal (16 pinned vCPUs, CPUs 0–15, 48 GiB RAM, cold runs over the pinned 100,000-row `HuggingFaceFW/fineweb-edu` `sample-10BT` Parquet sample, `max_length=4096`, `packing_strategy=bfd`, 1 discarded warm-up + 3 interleaved repeats per side).

### Primary row (`mistral-small-4-tokenization-cpu16`)

| Point | Base (`bbf58212`) | Head (`4b9cd3de`) | Speedup | Checks |
|---|---:|---:|---:|---|
| whole sample | 3,692,917.0 text-tokens/s | 8,148,802.5 text-tokens/s | **2.207x (+120.7%)** | `inputs`, `batch_digests`, `cold_launches`, `whole_launch` all pass |

- Median launch-to-exit: `44.1 s -> 28.6 s` (`15.5 s` saved in clock and `15.5 s` saved launch-to-exit; head warm-up `33.3 s`, ratio `1.07`).
- Process-tree CPU share: `0.70 -> 0.68` CPU-s per pinned CPU-second (well under the `1.05` cap).

### Companion end-to-end row (`mistral-small-4-data-processing-cpu16`)

| Point | Base (`bbf58212`) | Head (`4b9cd3de`) | Speedup | Checks |
|---|---:|---:|---:|---|
| whole sample | 3,273.2 rows/s | 5,379.8 rows/s | **1.644x (+64.4%)** | `inputs`, `batch_digests`, `cold_launches`, `whole_launch` all pass |

- Median launch-to-exit: `46.4 s -> 34.7 s` (`12.0 s` saved in clock, `11.7 s` saved launch-to-exit; process-tree CPU share `0.68 -> 0.62`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

Full interleaved comparison against base:

```bash
python scripts/benchmarks/reference/compare.py run mistral-small-4-tokenization-cpu16 --base bbf5821241d16218737b36fe9dba915892a99ee0 --repeats 3
python scripts/benchmarks/reference/compare.py run mistral-small-4-data-processing-cpu16 --base bbf5821241d16218737b36fe9dba915892a99ee0 --repeats 3
```

- Hardware: CPU-only, 16 pinned CPUs, 48 GiB RAM (Modal).
- Runtime: ~2 minutes for one cold `measure` launch (including sample fetch and tokenizer download); ~14 minutes for the full 3-repeat interleaved comparison of both rows.

## Platforms used

- **Modal**: 16-vCPU / 48 GiB RAM Linux containers for stage profiling, `ruff`/`pytest` verification, and official 3-repeat interleaved `compare.py` benchmark runs (~$0.27 per full 2-row comparison run).

## What it builds on

Nothing (pure Halo + existing `tokenizers`, `pyarrow`, `numpy`, and `datasets` dependencies).

## Limits

- The fast raw-text tokenization path applies to single-process raw-text preparation using Hugging Face fast tokenizers (`tokenizer_backend="hf"`); slow tokenizers, chat/VLM modes, multi-rank runs, and non-POSIX environments without `fork` fall back to the existing `coordinated_map` + `coordinated_filter` path.
- Direct Parquet loading applies to local `.parquet` files up to 1 GiB.
- Verification in the CPU-only container skipped optional `gigatoken` backend tests and cached-model tests requiring gated/unfetched Hub tokenizers.

## Acknowledgment

- Rules read and accepted by: `@luckeyfaraday`, 2026-12-05
