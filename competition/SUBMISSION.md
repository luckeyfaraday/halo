# Faster raw-text preparation for Mistral Small 4

- Track: `opt-mistral`
- Model: `mistralai/Mistral-Small-4-119B-2603`
- Category (optimization tracks): `tokenization`
- Reference row (optimization tracks): `mistral-small-4-tokenization-cpu16`
- Best-use tracks: `modal`
- Team lead: @luckeyfaraday
- Branch of the public fork that holds the final code: `release-tokenization`

## What changed and why

We batch raw text in groups of 256 for the fast tokenizer, drop empty rows inline and share Arrow buffers between forked workers. Direct Arrow packing avoids conversion to nested Python lists. Local Parquet reads skip an intermediate dataset cache.

## Result

The original reports identify private commit `da50d20a`. Release commit `beac1e338d32976f2ece44988f2d3ecbf88cb695` has the identical file tree and uses a GitHub no-reply address.

On the pinned FineWeb-Edu sample, tokenization rose from 4,013,094.0 to 8,031,848.1 text-tokens/s (2.001×). Full preparation rose from 3,873.6 to 6,761.8 rows/s (1.746×). The reference kit passed input, batch digest, cold launch and whole launch checks across three interleaved repetitions per side after one discarded warm-up per side.

## How to reproduce

At the checkout root in Halo 1.3.0 (Hopper), use an idle host with local scratch space.

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
python scripts/benchmarks/reference/compare.py run mistral-small-4-tokenization-cpu16 --base bbf5821241d16218737b36fe9dba915892a99ee0 --repeats 3
```

[Full writeup](https://huggingface.co/spaces/galerna/halo-mistral-tokenization)

## Platforms used

Modal hosted the Halo 1.3.0 Hopper image on one H100 host with 48 GiB RAM requested. Both benchmarks used 16 pinned CPUs. The two rows together took 858.7 seconds including setup in the function.

## What it builds on

The reference kit pins the Mistral Small 4 tokenizer and the FineWeb-Edu sample-10BT input. The implementation uses the existing Hugging Face tokenizers, NumPy and PyArrow libraries.

## Limits

These rates measure raw-text preparation on one host. The fast path requires a compatible fast tokenizer and POSIX fork support. It does not measure GPU training throughput.

## Acknowledgment

- Rules read and accepted by: `@luckeyfaraday`, 2026-12-05
