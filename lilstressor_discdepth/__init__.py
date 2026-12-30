"""lilstressor-uk-discdepth: Discourse-Depth 12L pure-neural Ukrainian word stress model."""
from __future__ import annotations

from .onnx_infer import DEFAULT_REPO_ID, DiscDepthOnnxStressor, WordStressDetail
from .vocab import ACUTE, TokenSpan, insert_stress_marks, strip_stress_marks, tokenize_text

__version__ = "1.0.0"
__all__ = [
    "ACUTE",
    "DEFAULT_REPO_ID",
    "DiscDepthOnnxStressor",
    "DiscDepthStressor",
    "StressorConfig",
    "TokenSpan",
    "UkrainianStressor",
    "WordStressDetail",
    "insert_stress_marks",
    "strip_stress_marks",
    "tokenize_text",
]


def __getattr__(name: str):
    if name in ("DiscDepthStressor", "StressorConfig", "UkrainianStressor"):
        from .infer import DiscDepthStressor
        from .model import StressorConfig, UkrainianStressor

        return {
            "DiscDepthStressor": DiscDepthStressor,
            "StressorConfig": StressorConfig,
            "UkrainianStressor": UkrainianStressor,
        }[name]
    raise AttributeError(f"module 'lilstressor_discdepth' has no attribute {name!r}")
