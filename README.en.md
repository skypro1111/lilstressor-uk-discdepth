# lilstressor-uk-discdepth (`v22_pure` Discourse-Depth 12L)

🌐 [Українська](README.md) · **English**

**Research / deep compact Ukrainian lexical stress architecture (`23.28M` params, only `+2.96%` over Dense 8L)** combining an **ONNX-native hierarchical `SentenceTopicBus`** with **weight-tied recurrent middle layers `[L2..L5] × 2` (12 effective layers)**, `loop1` deep supervision, and adaptive `8L ↔ 12L` early exit.

Pure neural (**zero dictionaries, zero morphological analyzers, zero `<unk>`**). Reaches **`96.36%` UK-StressBench v1.0.2**, **`99.77%` OOV (439/440)**, **`81.21%` Discourse Pair**, and **`83.00%` UNLP 2025 Official Macro-F1 (`89.21%` PR#3)** — **outperforming even our `767M` 2-teacher ensemble (`82.72%` UNLP / `99.55%` OOV)** while being **33× smaller**!

> **Which model should I choose?**
> - **[`skypro1111/lilstressor-uk`](https://github.com/skypro1111/lilstressor-uk)** *(default production model, Dense 8L `v22_pure`)* — fastest on 4-thread CPU (`12.4 ms`), 100% drop-in compatible with all prior `lilstressor` integrations, **`96.37%` UKSB / `82.42%` DiscP / `99.77%` OOV**.
> - **`skypro1111/lilstressor-uk-discdepth`** *(this repo, Discourse-Depth 12L `v22_pure`)* — research architecture delivering the highest **UNLP 2025 (`83.00%` / `89.21%` PR#3, `+1.64 pp`)**, long-tail homographs (`97.81%`), short phrases (`99.69%`), and adaptive `8L ↔ 12L` early exit.

- **Live Browser Demo (switch between `Dense 8L` & `DiscDepth`):** [Hugging Face Space](https://huggingface.co/spaces/skypro1111/lilstressor-uk)
- **Model Weights (ONNX `8L_fast` + `12L` + PyTorch):** [huggingface.co/skypro1111/lilstressor-uk-discdepth](https://huggingface.co/skypro1111/lilstressor-uk-discdepth) (`Apache-2.0`)
- **Production Default (`Dense 8L`):** [github.com/skypro1111/lilstressor-uk](https://github.com/skypro1111/lilstressor-uk) · [HF](https://huggingface.co/skypro1111/lilstressor-uk)
- **Active Teachers (`v22`):** [`modern-liberta-large-uk-stressor`](https://huggingface.co/skypro1111/modern-liberta-large-uk-stressor) (`410.1M`, `98.88%` UKSB) · [`roberta-wechsel-large-uk-stressor`](https://huggingface.co/skypro1111/roberta-wechsel-large-uk-stressor) (`356.7M`, `98.44%` UKSB)
- **Open Dataset & Benchmark:** [`uk-stress-dataset`](https://huggingface.co/datasets/skypro1111/uk-stress-dataset) · [`uk-stressbench`](https://huggingface.co/datasets/skypro1111/uk-stressbench)
- **Archived Teachers (`v16`, deprecated):** [`xlmr-large-uk-stressor`](https://huggingface.co/skypro1111/xlmr-large-uk-stressor) · [`lapa-12b-uk-stressor-lora`](https://huggingface.co/skypro1111/lapa-12b-uk-stressor-lora)

---

## Quick Start

```bash
# Lightweight CPU inference via ONNX Runtime (NO PyTorch)
pip install "git+https://github.com/skypro1111/lilstressor-uk-discdepth.git#egg=lilstressor-uk-discdepth[onnx]"

# PyTorch inference with adaptive 8L <-> 12L early exit (CPU / CUDA / MPS)
pip install "git+https://github.com/skypro1111/lilstressor-uk-discdepth.git#egg=lilstressor-uk-discdepth[pytorch]"
```

```python
from lilstressor_discdepth import DiscDepthOnnxStressor, DiscDepthStressor

# ONNX 12L (zero PyTorch — 96.36% UKSB, 83.00% UNLP Off, 81.21% DiscP)
stressor = DiscDepthOnnxStressor.from_pretrained("skypro1111/lilstressor-uk-discdepth", variant="12l", threads=1)
print(stressor.stress("Вони підійшли до високих стін старого замку, а ключ від замку загубився."))

# Or ONNX 8L_fast (23.4 ms 1T Xeon — 96.18% UKSB, 83.00% UNLP Off)
fast = DiscDepthOnnxStressor.from_pretrained("skypro1111/lilstressor-uk-discdepth", variant="8l_fast", threads=1)

# Or PyTorch adaptive early exit (routes only 16.6% of ambiguous inputs to 12L)
pt = DiscDepthStressor.from_pretrained("skypro1111/lilstressor-uk-discdepth", mode="adaptive", early_exit_entropy=0.05)
```

```bash
# CLI & ONNX Export
lilstress-discdepth "Старий замок височів на скелі, а на дверях висів замок."
python scripts/export_onnx.py --ckpt stressor_v22_pure_discdepth_best.pt --out-dir ./exported_onnx
```

---

## Full Ecosystem Benchmarks (`skypro1111`)

All scores below are evaluated in **strict single-stress TTS mode** (`0` multi-stress violations, `0` benchmark leakage).

### 1. `UK-StressBench v1.0.2` (2,921 sentences, 7 orthogonal suites) + `XRay-Dev20`

| Model / Repository | Role | Params | **Composite** | Head mF1 | Long mF1 | Short | **Disc Pair** | Unamb | **OOV** | Rob | XRay-20 | ONNX CPU 1T/4T *(Xeon)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **[`lilstressor-uk-discdepth`](https://huggingface.co/skypro1111/lilstressor-uk-discdepth) (`12L` / `ee0.05`)** ★ | Research `v22_pure` | `23.28M` | **`96.36%`** | `99.47%` | **`97.81%`** | **`99.69%`** | `81.21%` | **`99.90%`** | **`99.77%`** | `99.58%` | **`99.37%`** | `30.2 / 16.8 ms` |
| **[`lilstressor-uk-discdepth`](https://huggingface.co/skypro1111/lilstressor-uk-discdepth) (`8L_fast`)** | Research `v22_pure` | `23.28M` | `96.18%` | `99.47%` | **`97.81%`** | **`99.69%`** | `80.00%` | **`99.90%`** | **`99.77%`** | `99.58%` | `99.30%` | **`23.4 / 13.9 ms`** |
| **[`lilstressor-uk`](https://huggingface.co/skypro1111/lilstressor-uk) (Dense 8L `v22_pure`)** | **Prod default** | `22.61M` | **`96.37%`** | `99.47%` | `97.29%` | `99.38%` | **`82.42%`** | `99.86%` | **`99.77%`** | `99.58%` | **`99.37%`** | `24.5 / 12.4 ms` |
| **[`modern-liberta-large-uk-stressor`](https://huggingface.co/skypro1111/modern-liberta-large-uk-stressor) (`v22`)** | Teacher 1 | `410.1M` | **`98.88%`** | **`100.00%`** | `99.27%` | **`100.00%`** | **`94.55%`** | `99.96%` | `99.32%` | `99.16%` | — | GPU (`bf16`) |
| **[`roberta-wechsel-large-uk-stressor`](https://huggingface.co/skypro1111/roberta-wechsel-large-uk-stressor) (`v22`)** | Teacher 2 | `356.7M` | `98.44%` | `99.65%` | **`99.58%`** | `99.38%` | `92.73%` | `99.94%` | `98.86%` | **`100.00%`** | — | GPU (`bf16`) |
| *`v22` 2-Teacher Ensemble (`0.65` + `0.35`)* | *Distillation* | *`766.8M`* | ***`99.00%`*** | ***`100.00%`*** | *`99.27%`* | ***`100.00%`*** | ***`95.15%`*** | ***`99.98%`*** | *`99.55%`* | *`99.16%`* | ***`99.58%`*** | *GPU (`bf16`)* |
| *`lilstressor-uk v21` (prev release)* | *Legacy `v21`* | *`22.61M`* | *`94.93%`* | *`99.12%`* | *`98.44%`* | *`98.45%`* | *`73.94%`* | *`99.88%`* | *`97.95%`* | *`100.00%`* | *`99.09%`* | *`25.0 / 13.9 ms`* |
| *`lilstressor-uk v17` (baseline prod)* | *Legacy `v17`* | *`22.61M`* | *`90.15%`* | *`97.31%`* | *`95.57%`* | *`98.45%`* | *`53.33%`* | *`99.57%`* | *`95.23%`* | *`99.16%`* | *`97.55%`* | — |
| *[`xlmr-large-uk-stressor`](https://huggingface.co/skypro1111/xlmr-large-uk-stressor) (v1.0)* | *Archived `v16`* | *`560M`* | *`93.59%`* | *`99.16%`* | *`97.40%`* | *`99.07%`* | *`74.55%`* | *`99.48%`* | *`92.27%`* | *`96.20%`* | — | *GPU (`bf16`)* |
| *[`lapa-12b-uk-stressor-lora`](https://huggingface.co/skypro1111/lapa-12b-uk-stressor-lora) (v1.0)* | *Archived `v16`* | *`12B`* | *`93.69%`* | *`97.88%`* | *`97.08%`* | *`99.38%`* | *`78.79%`* | *`99.51%`* | *`90.45%`* | *`98.31%`* | — | *GPU (NF4)* |

### 2. `UNLP 2025` Ukrainian Word Stress Benchmark (1,026 sentences)

| Model | Params | **Official Macro-F1** | **PR#3 Macro-F1** | Heteronym Acc | Unambiguous Acc |
|---|---:|---:|---:|---:|---:|
| **[`lilstressor-uk-discdepth`](https://huggingface.co/skypro1111/lilstressor-uk-discdepth) (`12L` / `ee0.05` / `8L_fast`)** ★ | `23.28M` | **`83.00%`** | **`89.21%`** | **`93.57%`** | `99.46%` *(8L: `99.48%`)* |
| **[`lilstressor-uk`](https://huggingface.co/skypro1111/lilstressor-uk) (Dense 8L `v22_pure`)** | `22.61M` | `81.36%` | `87.46%` | `93.13%` | **`99.55%`** |
| **[`modern-liberta-large-uk-stressor`](https://huggingface.co/skypro1111/modern-liberta-large-uk-stressor) (`v22`)** | `410.1M` | `82.41%` | — | `94.00%` | `99.61%` |
| **[`roberta-wechsel-large-uk-stressor`](https://huggingface.co/skypro1111/roberta-wechsel-large-uk-stressor) (`v22`)** | `356.7M` | `82.71%` | — | `94.00%` | `99.48%` |
| *`v22` 2-Teacher Ensemble (`0.65` + `0.35`)* | *`766.8M`* | *`82.72%`* | — | *`94.00%`* | *`99.61%`* |
| *`lilstressor-uk v21` (prev release)* | *`22.61M`* | *`78.63%`* | *`84.88%`* | *`92.37%`* | *`99.55%`* |
| *`lilstressor-uk v17` (baseline prod)* | *`22.61M`* | *`80.94%`* | *`87.44%`* | *`92.91%`* | *`99.46%`* |
| *[`xlmr-large-uk-stressor`](https://huggingface.co/skypro1111/xlmr-large-uk-stressor) (Archived `v16`)* | *`560M`* | *`84.85%`* | *`90.90%`* | *`94.44%`* | *`99.24%`* |
| *[`lapa-12b-uk-stressor-lora`](https://huggingface.co/skypro1111/lapa-12b-uk-stressor-lora) (Archived `v16`)* | *`12B`* | *`82.79%`* | *`88.95%`* | *`94.11%`* | *`99.25%`* |

---

## Citation & License

- **Code:** `MIT` ([LICENSE](LICENSE)) · **Weights:** `Apache-2.0` (`skypro1111/lilstressor-uk-discdepth`)

```bibtex
@misc{kravchenko2026lilstressordiscdepth,
  author = {Kravchenko, Serhii},
  title  = {lilstressor-uk-discdepth: Discourse-Bus and Recurrent-Depth Architecture for Compact Ukrainian Word Stress},
  year   = {2026},
  url    = {https://github.com/skypro1111/lilstressor-uk-discdepth}
}
```
