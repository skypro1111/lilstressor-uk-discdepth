"""Command-line interface for `lilstressor-uk-discdepth` (`lilstress-discdepth`)."""
from __future__ import annotations

import argparse
import json
import sys

from .onnx_infer import DEFAULT_REPO_ID, DiscDepthOnnxStressor
from .vocab import ACUTE


def main() -> None:
    ap = argparse.ArgumentParser(description="lilstressor-uk-discdepth — Discourse-Depth 12L Ukrainian word stress CLI")
    ap.add_argument("text", nargs="?", help="Ukrainian text to stress (reads stdin if omitted)")
    ap.add_argument("--model", default=DEFAULT_REPO_ID, help="Hugging Face repo ID or local path")
    ap.add_argument("--backend", default="onnx", choices=("onnx", "pytorch"))
    ap.add_argument(
        "--variant",
        default="12l",
        choices=("8l_fast", "12l", "adaptive"),
        help="Depth mode: '12l' (full recurrent depth), '8l_fast' (fast 8L pass), or 'adaptive' (PyTorch ee0.05)",
    )
    ap.add_argument("--early-exit-entropy", type=float, default=0.05, help="PyTorch adaptive early-exit entropy threshold")
    ap.add_argument("--device", default="auto", help="PyTorch device (auto|cpu|cuda|mps)")
    ap.add_argument("--threads", type=int, default=1, help="ONNX Runtime CPU threads")
    ap.add_argument("--mark", default=ACUTE, help="Stress mark character (default: combining acute \\u0301)")
    ap.add_argument("--before-vowel", action="store_true", help="Place mark before the stressed vowel instead of after")
    ap.add_argument("--analyze", action="store_true", help="Output JSON with per-word probabilities and top-2 alternatives")
    args = ap.parse_args()

    if args.backend == "onnx":
        onnx_var = "8l_fast" if args.variant == "8l_fast" else "12l"
        model = DiscDepthOnnxStressor.from_pretrained(args.model, variant=onnx_var, threads=args.threads)
    else:
        from .infer import DiscDepthStressor

        model = DiscDepthStressor.from_pretrained(
            args.model,
            device=args.device,
            mode=args.variant,
            early_exit_entropy=args.early_exit_entropy,
        )

    lines = [args.text] if args.text is not None else [line.rstrip("\n") for line in sys.stdin]
    for line in lines:
        if not line.strip():
            print(line)
            continue
        if args.analyze:
            res = model.analyze(line, mark=args.mark, before_vowel=args.before_vowel)
            print(json.dumps(res, ensure_ascii=False))
        else:
            print(model.stress(line, mark=args.mark, before_vowel=args.before_vowel))


if __name__ == "__main__":
    main()
