"""Parity and edge-case tests for fast raw-text tokenization, fast BFD packing, and direct Parquet loading."""

from __future__ import annotations

import gc

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast
from trl.data_utils import _pack_bfd

from halo.data.pipeline.coordinated_map import _pack_bfd_truncate, coordinated_pack, scratch_dataset_maps
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources.loading import load_dataset_from_source


@pytest.fixture(scope="module")
def fast_tokenizer() -> PreTrainedTokenizerFast:
    corpus = [
        "the quick brown fox jumps over the lazy dog",
        "alpha beta gamma delta epsilon zeta eta theta",
        "hello world 12345 foo bar baz qux",
    ]
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=260, special_tokens=["<eos>", "<pad>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    backend.train_from_iterator(corpus, trainer)
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>", pad_token="<pad>")


class _SlowMirrorTokenizer:
    """Wraps a fast tokenizer without exposing ``backend_tokenizer`` to exercise the fallback path."""

    def __init__(self, inner: PreTrainedTokenizerFast) -> None:
        self._inner = inner
        self.eos_token_id = inner.eos_token_id
        self.pad_token_id = inner.pad_token_id
        self.name_or_path = "slow-mirror"
        self.vocab_size = inner.vocab_size

    def __len__(self) -> int:
        return len(self._inner)

    def __call__(self, *args, **kwargs):
        return self._inner(*args, **kwargs)


@pytest.mark.parametrize("pack_sequences", [False, True])
@pytest.mark.parametrize("append_eos", [True, False])
def test_fast_text_tokenization_matches_fallback_bit_for_bit(
    fast_tokenizer, tmp_path, monkeypatch, pack_sequences, append_eos
):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    texts = [
        "",
        "the quick brown fox",
        None,
        "alpha beta gamma delta epsilon zeta eta theta " * 4,
        "",
        "hello world 12345",
    ]
    dataset = Dataset.from_dict({"text": texts})
    slow = _SlowMirrorTokenizer(fast_tokenizer)

    fast_cfg = PreprocessingConfig(
        model_name_or_path="tiny",
        mode="text",
        max_length=12,
        pack_sequences=pack_sequences,
        append_eos=append_eos,
        num_proc=2,
    )
    slow_cfg = PreprocessingConfig(
        model_name_or_path="tiny",
        mode="text",
        max_length=12,
        pack_sequences=pack_sequences,
        append_eos=append_eos,
        num_proc=1,
    )

    fast_out = tokenize_dataset(dataset, fast_tokenizer, fast_cfg, "train")
    slow_out = tokenize_dataset(dataset, slow, slow_cfg, "train")

    assert fast_out["input_ids"] == slow_out["input_ids"]
    if pack_sequences:
        assert "attention_mask" not in fast_out.column_names
    else:
        assert fast_out["attention_mask"] == slow_out["attention_mask"]


def test_fast_text_tokenization_restores_backend_padding_and_truncation(fast_tokenizer):
    backend = fast_tokenizer.backend_tokenizer
    backend.enable_padding(pad_id=fast_tokenizer.pad_token_id, pad_token="<pad>")
    backend.enable_truncation(max_length=4)
    try:
        dataset = Dataset.from_dict({"text": ["alpha beta gamma delta epsilon zeta eta theta"]})
        config = PreprocessingConfig(
            model_name_or_path="tiny", mode="text", max_length=64, pack_sequences=True, num_proc=1
        )
        tokenized = tokenize_dataset(dataset, fast_tokenizer, config, "train")
        assert len(tokenized["input_ids"][0]) > 4, "stale backend truncation leaked into text tokenization"
        assert backend.padding is not None and backend.truncation is not None
        assert backend.truncation["max_length"] == 4
    finally:
        backend.no_padding()
        backend.no_truncation()


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_pack_bfd_truncate_matches_trl_on_sliced_and_multicolumn_tables(dtype):
    rng = np.random.default_rng(7)
    lengths = np.where(
        rng.random(1200) < 0.05,
        0,
        np.where(rng.random(1200) < 0.15, rng.integers(32, 96, 1200), rng.integers(1, 32, 1200)),
    )
    offsets = np.concatenate(([0], np.cumsum(lengths))).astype(np.int32)
    ids = rng.integers(1, 500, int(offsets[-1]), dtype=dtype)
    labels = rng.integers(-100, 500, int(offsets[-1]), dtype=dtype)
    table = pa.table(
        {
            "input_ids": pa.ListArray.from_arrays(offsets, ids),
            "labels": pa.ListArray.from_arrays(offsets, labels),
        }
    )

    # Test both offset=0 and offset>0 (sliced Arrow table) as coordinated_pack passes 1000-row slices.
    for start in (0, 200, 1000):
        batch = table.slice(start, 200)
        expected = _pack_bfd(batch, 32, on_seq_length_overflow="truncate")
        actual = _pack_bfd_truncate(batch, 32)
        assert actual.equals(expected), f"mismatch at slice start={start}"


def test_scratch_in_memory_pack_matches_cached_pack(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    rng = np.random.default_rng(11)
    rows = [rng.integers(1, 100, int(n)).tolist() for n in rng.integers(1, 40, 1250)]
    ds = Dataset.from_dict({"input_ids": rows})

    cached = coordinated_pack(ds, seq_length=32, strategy="bfd", num_proc=2)
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        in_memory = coordinated_pack(ds, seq_length=32, strategy="bfd", num_proc=2)

    assert in_memory[:] == cached[:]


def test_forked_text_tokenization_matches_single_process(fast_tokenizer, monkeypatch):
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    texts = [f"the quick brown fox {i}" if i % 7 else "" for i in range(2500)]
    ds = Dataset.from_dict({"text": texts})

    cfg_1 = PreprocessingConfig(
        model_name_or_path="tiny", mode="text", max_length=64, pack_sequences=True, append_eos=True, num_proc=1
    )
    cfg_2 = PreprocessingConfig(
        model_name_or_path="tiny", mode="text", max_length=64, pack_sequences=True, append_eos=True, num_proc=2
    )
    out_1 = tokenize_dataset(ds, fast_tokenizer, cfg_1, "train")
    out_2 = tokenize_dataset(ds, fast_tokenizer, cfg_2, "train")
    gc.collect()
    assert out_2["input_ids"] == out_1["input_ids"]


def test_forked_in_memory_pack_matches_single_process(tmp_path):
    rng = np.random.default_rng(19)
    rows = [rng.integers(1, 100, int(n)).tolist() for n in rng.integers(1, 40, 4200)]
    ds = Dataset.from_dict({"input_ids": rows})

    with scratch_dataset_maps(str(tmp_path / "scratch")):
        out_1 = coordinated_pack(ds, seq_length=32, strategy="bfd", num_proc=1)
        out_2 = coordinated_pack(ds, seq_length=32, strategy="bfd", num_proc=2)
    gc.collect()
    assert out_2[:] == out_1[:]


def test_direct_parquet_load_handles_valid_empty_and_corrupt_files(tmp_path):
    valid = tmp_path / "valid.parquet"
    pq.write_table(pa.table({"text": ["hello", "world"]}), valid)
    loaded = load_dataset_from_source(str(valid))
    assert loaded["train"]["text"] == ["hello", "world"]

    empty = tmp_path / "empty.parquet"
    pq.write_table(pa.table({"text": pa.array([], type=pa.string())}), empty)
    assert len(load_dataset_from_source(str(empty))["train"]) == 0

    corrupt = tmp_path / "corrupt.parquet"
    corrupt.write_bytes(b"not a parquet file")
    with pytest.raises(FileNotFoundError, match="save_to_disk"):
        load_dataset_from_source(str(corrupt))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
