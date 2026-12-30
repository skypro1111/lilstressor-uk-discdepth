"""PyTorch inference API for `lilstressor-uk-discdepth` with adaptive 8L <-> 12L early exit."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .data import collate_stressor_batch, encode_tokens_for_inference
from .model import StressorConfig, UkrainianStressor
from .onnx_infer import DEFAULT_REPO_ID, DiscDepthOnnxStressor, WordStressDetail, chunk_tokens, decode_chunk_logits
from .vocab import ACUTE, TokenSpan, insert_stress_marks, strip_stress_marks, tokenize_text

DEFAULT_PT_FILE = "stressor_v22_pure_discdepth_best.pt"


def _resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class DiscDepthStressor:
    """PyTorch runtime for `UkrainianStressor` (Discourse-Depth 12L + SentenceTopicBus).

    Supports three depth modes out of the box from a single checkpoint:
      - `mode="adaptive"` (default, `early_exit_entropy=0.05`): routes only ~16.6% of ambiguous
        sentences to 12L while keeping full 12L accuracy (`96.36%` UKSB / `83.00%` UNLP).
      - `mode="8l_fast"`: always exits after Pass 1 (8L + SentenceTopicBus, `max_mid_loops=1`).
      - `mode="12l"`: always runs both recurrent middle passes (`max_mid_loops=2`).
    """

    def __init__(
        self,
        model: UkrainianStressor,
        *,
        device: str | torch.device = "auto",
        mode: str = "adaptive",
        early_exit_entropy: float | None = 0.05,
    ):
        self.device = _resolve_device(device)
        self.model = model.to(self.device).eval()
        self.cfg = model.cfg
        self.mode = mode.lower()
        self.early_exit_entropy = early_exit_entropy
        self.last_early_exit_frac: float | None = None

    def _depth_kwargs(self) -> dict:
        if self.mode in ("8l", "8l_fast", "fast"):
            return {"max_mid_loops": 1, "early_exit_entropy": None}
        if self.mode in ("12l", "full", "deep"):
            return {"max_mid_loops": None, "early_exit_entropy": None}
        return {"max_mid_loops": None, "early_exit_entropy": self.early_exit_entropy}

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        device: str | torch.device = "auto",
        mode: str = "adaptive",
        early_exit_entropy: float | None = 0.05,
    ) -> "DiscDepthStressor":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = StressorConfig.from_dict(ckpt["config"])
        model = UkrainianStressor(cfg)
        state = ckpt.get("ema_model") or ckpt.get("model") or ckpt.get("state_dict") or ckpt
        model.load_state_dict(state, strict=True)
        return cls(model, device=device, mode=mode, early_exit_entropy=early_exit_entropy)

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: str | Path = DEFAULT_REPO_ID,
        *,
        filename: str | None = None,
        device: str | torch.device = "auto",
        mode: str = "adaptive",
        early_exit_entropy: float | None = 0.05,
        revision: str | None = None,
    ) -> "DiscDepthStressor":
        """Load PyTorch checkpoint from a local path or Hugging Face Hub."""
        p = Path(repo_or_dir)
        if p.is_file():
            ckpt_path = p
        elif p.is_dir():
            if filename is None:
                cfg_p = p / "config.json"
                if cfg_p.exists():
                    filename = json.loads(cfg_p.read_text(encoding="utf-8")).get("pytorch_file")
                filename = filename or DEFAULT_PT_FILE
            ckpt_path = p / filename
        else:
            from huggingface_hub import hf_hub_download

            if filename is None:
                try:
                    cfg_p = Path(hf_hub_download(str(repo_or_dir), filename="config.json", revision=revision))
                    filename = json.loads(cfg_p.read_text(encoding="utf-8")).get("pytorch_file")
                except Exception:
                    filename = None
                filename = filename or DEFAULT_PT_FILE
            ckpt_path = Path(hf_hub_download(str(repo_or_dir), filename=filename, revision=revision))
        return cls.from_checkpoint(ckpt_path, device=device, mode=mode, early_exit_entropy=early_exit_entropy)

    @torch.inference_mode()
    def predict_word_logits(self, tokens: list[TokenSpan]) -> np.ndarray:
        if not tokens:
            return np.zeros((0, 2), dtype=np.float32)
        feats = encode_tokens_for_inference(
            tokens,
            max_word_chars=self.cfg.max_word_chars,
            word_buckets=self.cfg.word_buckets,
            ngram_buckets=self.cfg.ngram_buckets,
        )
        batch = collate_stressor_batch([feats], include_targets=False)
        dev_batch = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        out = self.model(
            char_ids=dev_batch["char_ids"],
            char_mask=dev_batch["char_mask"],
            vowel_mask=dev_batch["vowel_mask"],
            upper_mask=dev_batch["upper_mask"],
            word_mask=dev_batch["word_mask"],
            uk_word_mask=dev_batch["uk_word_mask"],
            word_hash_ids=dev_batch["word_hash_ids"],
            ngram_ids=dev_batch["ngram_ids"],
            isolated_words=False,
            return_morph=False,
            **self._depth_kwargs(),
        )
        if "early_exit_frac" in out:
            self.last_early_exit_frac = float(out["early_exit_frac"].item())
        return out["stress_logits"][0].float().cpu().numpy()

    def stress_text(
        self,
        text: str,
        *,
        mark: str = ACUTE,
        before_vowel: bool = False,
        strip_existing: bool = True,
        include_monosyllables: bool = False,
        return_details: bool = False,
    ) -> str | tuple[str, list[WordStressDetail]]:
        clean = strip_stress_marks(text) if strip_existing else text
        tokens = tokenize_text(clean)
        if not tokens:
            return (clean, []) if return_details else clean
        chunks = chunk_tokens(tokens, max_words=min(180, self.cfg.max_seq_words))
        all_pos: list[int] = []
        all_details: list[WordStressDetail] = []
        for ch in chunks:
            logits = self.predict_word_logits(ch)
            pos, det = decode_chunk_logits(ch, logits, include_monosyllables=include_monosyllables)
            all_pos.extend(pos)
            all_details.extend(det)
        stressed = insert_stress_marks(clean, all_pos, mark=mark, before_vowel=before_vowel)
        return (stressed, all_details) if return_details else stressed

    def stress(self, text: str, **kwargs) -> str:
        return self.stress_text(text, **kwargs)  # type: ignore[return-value]

    def analyze(self, text: str, **kwargs) -> dict:
        stressed, details = self.stress_text(text, return_details=True, **kwargs)
        return {
            "text": stressed,
            "mode": self.mode,
            "early_exit_frac": self.last_early_exit_frac,
            "words": [
                {
                    "start": d.start,
                    "end": d.end,
                    "surface": d.surface,
                    "stress_idx": d.stress_idx,
                    "confidence": round(d.confidence, 4),
                    "top2": [(idx, round(p, 4)) for idx, p in d.top2],
                }
                for d in details
            ],
        }

    @torch.inference_mode()
    def stress_batch(
        self,
        texts: list[str],
        *,
        mark: str = ACUTE,
        before_vowel: bool = False,
        strip_existing: bool = True,
        include_monosyllables: bool = False,
    ) -> list[str]:
        if not texts:
            return []
        cleans = [strip_stress_marks(t) if strip_existing else t for t in texts]
        tok_lists = [tokenize_text(c) for c in cleans]
        max_w = min(180, self.cfg.max_seq_words)
        if any(len(tl) == 0 or len(tl) > max_w for tl in tok_lists):
            return [
                self.stress_text(
                    c, mark=mark, before_vowel=before_vowel, strip_existing=False, include_monosyllables=include_monosyllables
                )  # type: ignore[misc]
                for c in cleans
            ]
        feats_list = [
            encode_tokens_for_inference(
                tl,
                max_word_chars=self.cfg.max_word_chars,
                word_buckets=self.cfg.word_buckets,
                ngram_buckets=self.cfg.ngram_buckets,
            )
            for tl in tok_lists
        ]
        batch = collate_stressor_batch(feats_list, include_targets=False)
        dev_batch = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        out_d = self.model(
            char_ids=dev_batch["char_ids"],
            char_mask=dev_batch["char_mask"],
            vowel_mask=dev_batch["vowel_mask"],
            upper_mask=dev_batch["upper_mask"],
            word_mask=dev_batch["word_mask"],
            uk_word_mask=dev_batch["uk_word_mask"],
            word_hash_ids=dev_batch["word_hash_ids"],
            ngram_ids=dev_batch["ngram_ids"],
            isolated_words=False,
            return_morph=False,
            **self._depth_kwargs(),
        )
        if "early_exit_frac" in out_d:
            self.last_early_exit_frac = float(out_d["early_exit_frac"].item())
        logits = out_d["stress_logits"].float().cpu().numpy()

        out: list[str] = []
        for b, (c, tl) in enumerate(zip(cleans, tok_lists)):
            pos, _ = decode_chunk_logits(tl, logits[b, : len(tl)], include_monosyllables=include_monosyllables)
            out.append(insert_stress_marks(c, pos, mark=mark, before_vowel=before_vowel))
        return out


__all__ = ["DiscDepthOnnxStressor", "DiscDepthStressor", "WordStressDetail"]
