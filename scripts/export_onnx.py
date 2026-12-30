#!/usr/bin/env python3
"""Export Discourse-Depth 12L UkrainianStressor to BOTH ONNX graphs (`8l_fast` and `12l`),
verify dynamic-shape numerical parity against PyTorch, and benchmark CPU ONNX Runtime latency.

Examples:
    # Export both model.onnx (8L_fast) and model_12l.onnx (12L) from a checkpoint:
    python scripts/export_onnx.py --ckpt stressor_v22_pure_discdepth_best.pt --out-dir ./exported_onnx

    # Smoke-test export & parity on a fresh Discourse-Depth model:
    python scripts/export_onnx.py --bench-iters 30
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lilstressor_discdepth.data import collate_stressor_batch, encode_tokens_for_inference  # noqa: E402
from lilstressor_discdepth.infer import DiscDepthStressor  # noqa: E402
from lilstressor_discdepth.model import StressorConfig, UkrainianStressor  # noqa: E402
from lilstressor_discdepth.onnx_infer import DiscDepthOnnxStressor  # noqa: E402
from lilstressor_discdepth.vocab import tokenize_text  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class DiscDepthOnnxWrapper(nn.Module):
    """Inference-only wrapper supporting both `max_mid_loops=1` (8L_fast) and `max_mid_loops=2` (12L)."""

    def __init__(self, model: UkrainianStressor, max_mid_loops: int | None = None):
        super().__init__()
        self.model = model
        self.max_mid_loops = max_mid_loops

    def forward(
        self,
        char_ids: torch.Tensor,
        char_mask: torch.Tensor,
        vowel_mask: torch.Tensor,
        upper_mask: torch.Tensor,
        word_mask: torch.Tensor,
        uk_word_mask: torch.Tensor,
        word_hash_ids: torch.Tensor,
        ngram_ids: torch.Tensor,
    ) -> torch.Tensor:
        out = self.model(
            char_ids=char_ids,
            char_mask=char_mask,
            vowel_mask=vowel_mask,
            upper_mask=upper_mask,
            word_mask=word_mask,
            uk_word_mask=uk_word_mask,
            word_hash_ids=word_hash_ids,
            ngram_ids=ngram_ids,
            isolated_words=False,
            return_morph=False,
            max_mid_loops=self.max_mid_loops,
        )
        return out["stress_logits"]


def export_and_verify(
    model: UkrainianStressor,
    out_path: Path,
    *,
    max_mid_loops: int,
    opset: int = 17,
    bench_iters: int = 120,
) -> dict:
    model_cpu = model.to("cpu").eval()
    wrapper = DiscDepthOnnxWrapper(model_cpu, max_mid_loops=max_mid_loops).eval()

    # Multi-sentence dummy batch with dynamic dims > 1 so SentenceTopicBus & RoPE stay fully dynamic
    dummy_texts = [
        "Старий замок височів на скелі біля вікна. Ключ від замку загубився в траві.",
        "Носили наші перші стрільці складані шапки з дашком! Де ти був учора? Ми чекали біля дороги.",
    ]
    feats = [
        encode_tokens_for_inference(
            tokenize_text(t),
            max_word_chars=model_cpu.cfg.max_word_chars,
            word_buckets=model_cpu.cfg.word_buckets,
            ngram_buckets=model_cpu.cfg.ngram_buckets,
        )
        for t in dummy_texts
    ]
    batch = collate_stressor_batch(feats, include_targets=False)
    in_names = [
        "char_ids",
        "char_mask",
        "vowel_mask",
        "upper_mask",
        "word_mask",
        "uk_word_mask",
        "word_hash_ids",
        "ngram_ids",
    ]
    inputs = tuple(batch[k] for k in in_names)
    dyn_axes = {
        "char_ids": {0: "batch", 1: "words", 2: "chars"},
        "char_mask": {0: "batch", 1: "words", 2: "chars"},
        "vowel_mask": {0: "batch", 1: "words", 2: "chars"},
        "upper_mask": {0: "batch", 1: "words", 2: "chars"},
        "word_mask": {0: "batch", 1: "words"},
        "uk_word_mask": {0: "batch", 1: "words"},
        "word_hash_ids": {0: "batch", 1: "words"},
        "ngram_ids": {0: "batch", 1: "words", 2: "ngrams"},
        "stress_logits": {0: "batch", 1: "words", 2: "chars_plus_one"},
    }

    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            inputs,
            str(out_path),
            input_names=in_names,
            output_names=["stress_logits"],
            dynamic_axes=dyn_axes,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    test_batches = [
        ["Привіт, світе!"],
        ["Старий замок височів над річкою, а біля вікна стояли дві медсестри та читали нові книжки."],
        ["Я хотіла сама поїхати в гори на цілий тиждень, і батьки врешті погодилися. Але брати мені не дозволили."],
        [
            "Уряд видав указ.",
            "Це була справжня мука, але біла мука закінчилася.",
            "Волонтери вивезли з Бахмута старий фотоальбом, а розробник тестував вайбкодинг.",
            "Два місяці минуло, хоча минулі місяці були теплими, а високі гори виднілися на обрії.",
        ],
    ]
    max_diff = 0.0
    for bi, texts in enumerate(test_batches):
        f = [
            encode_tokens_for_inference(
                tokenize_text(t),
                max_word_chars=model_cpu.cfg.max_word_chars,
                word_buckets=model_cpu.cfg.word_buckets,
                ngram_buckets=model_cpu.cfg.ngram_buckets,
            )
            for t in texts
        ]
        b = collate_stressor_batch(f, include_targets=False)
        with torch.inference_mode():
            pt_out = wrapper(*tuple(b[k] for k in in_names)).numpy()
        feeds = {k: b[k].numpy().astype(np.bool_ if k.endswith("_mask") else np.int64) for k in in_names}
        (ort_out,) = sess.run(["stress_logits"], feeds)
        diff = float(np.max(np.abs(pt_out - ort_out)))
        max_diff = max(max_diff, diff)
        print(f"  [parity {out_path.name}] batch {bi} shape={pt_out.shape}: max_abs_diff={diff:.2e}")
        assert diff <= 2e-4, f"ONNX parity mismatch for {out_path}: {diff}"

    # Verify string-level equality with PyTorch DiscDepthStressor
    mode = "8l_fast" if max_mid_loops == 1 else "12l"
    pt_s = DiscDepthStressor(model_cpu, device="cpu", mode=mode)
    ort_s = DiscDepthOnnxStressor(
        out_path,
        word_buckets=model_cpu.cfg.word_buckets,
        ngram_buckets=model_cpu.cfg.ngram_buckets,
        max_word_chars=model_cpu.cfg.max_word_chars,
        max_seq_words=model_cpu.cfg.max_seq_words,
        threads=1,
    )
    for t in test_batches[1] + test_batches[2] + test_batches[3]:
        assert ort_s.stress(t) == pt_s.stress(t), f"End-to-end mismatch on: {t}"

    lat = {}
    if bench_iters > 0:
        bench_sents = [
            "Старий замок височів на скелі біля вікна, де наші перші стрільці носили складані шапки.",
            "Уряд ухвалив рішення щодо громадського транспорту, хоча при цьому залишається чимало складних питань.",
            "Минуло два місяці від нашої зустрічі, і за цей час з'явилися нові книжки та свіжі думки.",
        ]
        for threads in (1, 4):
            os_t = DiscDepthOnnxStressor(out_path, threads=threads)
            for _ in range(10):
                os_t.stress(bench_sents[0])
            ts = []
            for i in range(bench_iters):
                t0 = time.perf_counter()
                os_t.stress(bench_sents[i % len(bench_sents)])
                ts.append((time.perf_counter() - t0) * 1000.0)
            p50, p95 = np.percentile(ts, [50, 95])
            lat[f"cpu_{threads}t_p50_ms"] = round(float(p50), 2)
            lat[f"cpu_{threads}t_p95_ms"] = round(float(p95), 2)
            print(f"  [bench {out_path.name}] ONNX CPU ({threads}T): p50={p50:.2f}ms | p95={p95:.2f}ms")

    return {
        "file": out_path.name,
        "bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
        "max_abs_diff": max_diff,
        **lat,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Discourse-Depth 12L ONNX graphs (8L_fast + 12L) & verify parity")
    ap.add_argument("--ckpt", default="", help="Optional PyTorch checkpoint; fresh Discourse-Depth config if omitted")
    ap.add_argument("--out-dir", default="", help="Output directory for model.onnx and model_12l.onnx (tempdir if omitted)")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--bench-iters", type=int, default=120)
    args = ap.parse_args()

    torch.manual_seed(0)
    if args.ckpt:
        stressor = DiscDepthStressor.from_checkpoint(args.ckpt, device="cpu", mode="12l")
        model = stressor.model
    else:
        cfg = StressorConfig(
            arch_version="v6",
            d_char=128,
            d_word_char=128,
            d_model=384,
            n_layers=8,
            n_heads=6,
            d_ff=768,
            discourse_bus=True,
            discourse_bus_dim=192,
            discourse_max_sents=8,
            recurrent_mid_loops=2,
        )
        model = UkrainianStressor(cfg).eval()

    tmp_ctx = tempfile.TemporaryDirectory() if not args.out_dir else None
    out_dir = Path(args.out_dir) if args.out_dir else Path(tmp_ctx.name)  # type: ignore[union-attr]
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Exporting 8L_fast ONNX -> {out_dir / 'model.onnx'} ...")
    info_8l = export_and_verify(model, out_dir / "model.onnx", max_mid_loops=1, opset=args.opset, bench_iters=args.bench_iters)
    print(f"  8L_fast OK: {info_8l['bytes'] / 1e6:.2f} MB | sha256={info_8l['sha256'][:12]}...")

    print(f"Exporting 12L ONNX -> {out_dir / 'model_12l.onnx'} ...")
    info_12l = export_and_verify(model, out_dir / "model_12l.onnx", max_mid_loops=2, opset=args.opset, bench_iters=args.bench_iters)
    print(f"  12L OK:     {info_12l['bytes'] / 1e6:.2f} MB | sha256={info_12l['sha256'][:12]}...")

    if tmp_ctx is not None:
        tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
