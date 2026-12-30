"""Unit tests for lilstressor-uk-discdepth (tokenizer, NumPy ONNX encoding, Discourse-Depth 12L forward + ONNX parity)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from lilstressor_discdepth.onnx_infer import chunk_tokens, encode_batch_numpy
from lilstressor_discdepth.vocab import ACUTE, insert_stress_marks, strip_stress_marks, tokenize_text


def test_tokenizer_lossless_roundtrip():
    text = "Договір найму №42: 100% — «Старий замок», п'ятниця, все-таки! Вайбкодинг."
    toks = tokenize_text(text)
    assert any(t.surface == "замок" and t.is_uk_word for t in toks)
    assert any(t.surface == "п'ятниця" and t.is_uk_word for t in toks)
    assert any(t.surface == "Вайбкодинг" and t.is_uk_word for t in toks)
    stressed = insert_stress_marks(text, [1, 9], mark=ACUTE)
    assert strip_stress_marks(stressed) == text


def test_encode_batch_numpy_shapes_and_types():
    texts = ["Договір найму.", "На волі запрягли плуг, а на велику катаюсь щодня."]
    tok_lists = [tokenize_text(t) for t in texts]
    batch = encode_batch_numpy(tok_lists, word_buckets=65536, ngram_buckets=65536)
    assert batch["char_ids"].dtype == np.int64
    assert batch["vowel_mask"].dtype == np.bool_
    assert batch["char_ids"].shape[0] == 2
    assert batch["word_mask"][0].sum() == len(tok_lists[0])
    assert batch["word_mask"][1].sum() == len(tok_lists[1])


def test_chunk_tokens_splits_cleanly():
    long_text = " ".join(["Старий замок стояв на високій горі."] * 40)
    toks = tokenize_text(long_text)
    chunks = chunk_tokens(toks, max_words=60)
    assert len(chunks) > 1
    assert sum(len(c) for c in chunks) == len(toks)


def test_discdepth_pytorch_modes_and_onnx_parity(tmp_path: Path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")

    import importlib.util

    from lilstressor_discdepth.infer import DiscDepthStressor
    from lilstressor_discdepth.model import StressorConfig, UkrainianStressor
    from lilstressor_discdepth.onnx_infer import DiscDepthOnnxStressor

    exp_path = Path(__file__).resolve().parents[1] / "scripts" / "export_onnx.py"
    spec = importlib.util.spec_from_file_location("export_onnx", exp_path)
    exp_mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(exp_mod)
    export_and_verify = exp_mod.export_and_verify

    torch.manual_seed(0)
    cfg = StressorConfig(
        arch_version="v6",
        d_char=32,
        char_conv_layers=1,
        d_word_char=32,
        word_buckets=256,
        ngram_buckets=256,
        d_hash=16,
        d_model=64,
        n_layers=6,
        n_heads=4,
        d_ff=128,
        discourse_bus=True,
        discourse_bus_dim=32,
        discourse_max_sents=8,
        recurrent_mid_loops=2,
    )
    model = UkrainianStressor(cfg).eval()

    text = "Старий замок височів на скелі. Ключ від замку загубився."
    for mode in ("8l_fast", "adaptive", "12l"):
        s = DiscDepthStressor(model, device="cpu", mode=mode, early_exit_entropy=0.05)
        out = s.stress(text)
        assert ACUTE in out
        assert strip_stress_marks(out) == text

    onnx_8l = tmp_path / "model.onnx"
    onnx_12l = tmp_path / "model_12l.onnx"
    info_8l = export_and_verify(model, onnx_8l, max_mid_loops=1, bench_iters=0)
    info_12l = export_and_verify(model, onnx_12l, max_mid_loops=2, bench_iters=0)
    assert info_8l["max_abs_diff"] <= 2e-4
    assert info_12l["max_abs_diff"] <= 2e-4

    ort_12l = DiscDepthOnnxStressor(onnx_12l, word_buckets=256, ngram_buckets=256, threads=1)
    pt_12l = DiscDepthStressor(model, device="cpu", mode="12l")
    assert ort_12l.stress(text) == pt_12l.stress(text)
