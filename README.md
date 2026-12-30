# lilstressor-uk-discdepth (`v22_pure` Discourse-Depth 12L)

🌐 **Українська** · [English](README.en.md)

**Research / глибока компактна архітектура українського наголосу (`23.28M` параметрів, лише `+2.96%` до `Dense 8L`)** — поєднує **ONNX-сумісну міжреченнєву шину `SentenceTopicBus`** та **weight-tied рекурентну глибину середніх шарів `[L2..L5] × 2` (12 ефективних шарів)** із глибокою супервізією (`loop1_aux`) та адаптивним раннім виходом (`8L ↔ 12L`).

Повністю нейронна (**нуль словників, нуль морфологічних аналізаторів, нуль `<unk>`**). Досягає **`96.36%` UK-StressBench v1.0.2**, **`99.77%` OOV (439/440)**, **`81.21%` Discourse Pair** та **`83.00%` UNLP 2025 Official Macro-F1 (`89.21%` PR#3)** — **перевершуючи на UNLP 2025 та OOV навіть наш `767M` ансамбль учителів (`82.72%` UNLP / `99.55%` OOV)** при в **33× меншому розмірі**!

> **Яку модель обрати?**
> - **[`skypro1111/lilstressor-uk`](https://github.com/skypro1111/lilstressor-uk)** *(основна продакшн-модель за замовчуванням, Dense 8L `v22_pure`)* — найшвидша на 4-потоковому CPU (`12.4 ms`), 100% drop-in сумісна з усіма попередніми версіями `lilstressor`, **`96.37%` UKSB / `82.42%` DiscP / `99.77%` OOV**.
> - **`skypro1111/lilstressor-uk-discdepth`** *(цей репозиторій, Discourse-Depth 12L `v22_pure`)* — нова дослідницька архітектура для максимуму на **UNLP 2025 (`83.00%` / `89.21%` PR#3, `+1.64 pp`)**, рідкісних омографах (`97.81%`), коротких фразах (`99.69%`) та адаптивному 8L↔12L інференсі.

- **Живе демо у браузері (перемикання між `Dense 8L` та `DiscDepth`):** [Hugging Face Space](https://huggingface.co/spaces/skypro1111/lilstressor-uk)
- **Ваги моделі (ONNX `8L_fast` + `12L` + PyTorch):** [huggingface.co/skypro1111/lilstressor-uk-discdepth](https://huggingface.co/skypro1111/lilstressor-uk-discdepth) (`Apache-2.0`)
- **Основна продакшн-модель (`Dense 8L`):** [github.com/skypro1111/lilstressor-uk](https://github.com/skypro1111/lilstressor-uk) · [HF](https://huggingface.co/skypro1111/lilstressor-uk)
- **Актуальні вчителі (`v22`):** [`modern-liberta-large-uk-stressor`](https://huggingface.co/skypro1111/modern-liberta-large-uk-stressor) (`410.1M`, `98.88%` UKSB) · [`roberta-wechsel-large-uk-stressor`](https://huggingface.co/skypro1111/roberta-wechsel-large-uk-stressor) (`356.7M`, `98.44%` UKSB)
- **Відкриті дані та бенчмарк:** [`uk-stress-dataset`](https://huggingface.co/datasets/skypro1111/uk-stress-dataset) · [`uk-stressbench`](https://huggingface.co/datasets/skypro1111/uk-stressbench)
- **Архівні вчителі (`v16`, deprecated):** [`xlmr-large-uk-stressor`](https://huggingface.co/skypro1111/xlmr-large-uk-stressor) · [`lapa-12b-uk-stressor-lora`](https://huggingface.co/skypro1111/lapa-12b-uk-stressor-lora)

---

## Швидкий старт

### Встановлення

```bash
# Легкий CPU-інференс через ONNX Runtime (БЕЗ PyTorch)
pip install "git+https://github.com/skypro1111/lilstressor-uk-discdepth.git#egg=lilstressor-uk-discdepth[onnx]"

# PyTorch-інференс з адаптивним раннім виходом 8L <-> 12L (CPU / CUDA / MPS)
pip install "git+https://github.com/skypro1111/lilstressor-uk-discdepth.git#egg=lilstressor-uk-discdepth[pytorch]"

# Повне середовище (PyTorch + ONNX експорт + тести)
git clone https://github.com/skypro1111/lilstressor-uk-discdepth.git
cd lilstressor-uk-discdepth
pip install -e ".[all]"
```

### ONNX Runtime (без PyTorch — `12L` або швидкий `8L_fast`)

```python
from lilstressor_discdepth import DiscDepthOnnxStressor

# Повний 12-шаровий режим (model_12l.onnx — 96.36% UKSB, 83.00% UNLP Off, 81.21% DiscP)
stressor = DiscDepthOnnxStressor.from_pretrained("skypro1111/lilstressor-uk-discdepth", variant="12l", threads=1)
print(stressor.stress("Вони підійшли до високих стін старого замку, а ключ від замку загубився."))

# Або швидкий 8L_fast режим (model.onnx — 96.18% UKSB, 83.00% UNLP Off, 23.4 ms на 1T Xeon)
fast = DiscDepthOnnxStressor.from_pretrained("skypro1111/lilstressor-uk-discdepth", variant="8l_fast", threads=1)
print(fast.stress("Волонтери вивезли з Бахмута архів, а розробник тестував вайбкодинг."))
```

### PyTorch з адаптивним раннім виходом (`ee0.05`: лише `16.6%` абзаців ідуть у 12L!)

```python
from lilstressor_discdepth import DiscDepthStressor

# Адаптивний режим за замовчуванням: 96.36% UKSB / 83.00% UNLP при маршрутизації лише 16.6% на 12L
stressor = DiscDepthStressor.from_pretrained(
    "skypro1111/lilstressor-uk-discdepth",
    device="auto",
    mode="adaptive",          # також: "8l_fast" | "12l"
    early_exit_entropy=0.05,
)
print(stressor.stress("Це була справжня мука, але біла мука закінчилася."))
print(stressor.analyze("Старий замок височів на скелі."))
```

### CLI та експорт власних ONNX-графів

```bash
# CLI (ONNX 12L за замовчуванням)
lilstress-discdepth "Старий замок височів на скелі, а на дверях висів замок."
lilstress-discdepth --variant 8l_fast --threads 4 "Договір найму підписали вранці."
lilstress-discdepth --backend pytorch --variant adaptive --analyze "На велику катаюсь щодня."

# Експорт обох ONNX-графів (model.onnx + model_12l.onnx) із перевіркою паритету та CPU-бенчем
python scripts/export_onnx.py --ckpt stressor_v22_pure_discdepth_best.pt --out-dir ./exported_onnx
```

---

## Повні бенчмарки екосистеми (`skypro1111`)

Усі результати нижче пораховані у **суворому однонаголосному TTS-режимі** (`0` multi-stress порушень, `0` витоку бенчмарків у тренувальних даних).

### 1. `UK-StressBench v1.0.2` (2 921 речення, 7 ортогональних сьютів) + `XRay-Dev20`

| Модель / Репозиторій | Роль | Парам. | **Composite** | Head mF1 | Long mF1 | Short | **Disc Pair** | Unamb | **OOV** | Rob | XRay-20 | ONNX CPU 1T/4T *(Xeon)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **[`lilstressor-uk-discdepth`](https://huggingface.co/skypro1111/lilstressor-uk-discdepth) (`12L` / `ee0.05`)** ★ | Research `v22_pure` | `23.28M` | **`96.36%`** | `99.47%` | **`97.81%`** | **`99.69%`** | `81.21%` | **`99.90%`** | **`99.77%`** | `99.58%` | **`99.37%`** | `30.2 / 16.8 ms` |
| **[`lilstressor-uk-discdepth`](https://huggingface.co/skypro1111/lilstressor-uk-discdepth) (`8L_fast`)** | Research `v22_pure` | `23.28M` | `96.18%` | `99.47%` | **`97.81%`** | **`99.69%`** | `80.00%` | **`99.90%`** | **`99.77%`** | `99.58%` | `99.30%` | **`23.4 / 13.9 ms`** |
| **[`lilstressor-uk`](https://huggingface.co/skypro1111/lilstressor-uk) (Dense 8L `v22_pure`)** | **Прод дефолт** | `22.61M` | **`96.37%`** | `99.47%` | `97.29%` | `99.38%` | **`82.42%`** | `99.86%` | **`99.77%`** | `99.58%` | **`99.37%`** | `24.5 / 12.4 ms` |
| **[`modern-liberta-large-uk-stressor`](https://huggingface.co/skypro1111/modern-liberta-large-uk-stressor) (`v22`)** | Вчитель 1 | `410.1M` | **`98.88%`** | **`100.00%`** | `99.27%` | **`100.00%`** | **`94.55%`** | `99.96%` | `99.32%` | `99.16%` | — | GPU (`bf16`) |
| **[`roberta-wechsel-large-uk-stressor`](https://huggingface.co/skypro1111/roberta-wechsel-large-uk-stressor) (`v22`)** | Вчитель 2 | `356.7M` | `98.44%` | `99.65%` | **`99.58%`** | `99.38%` | `92.73%` | `99.94%` | `98.86%` | **`100.00%`** | — | GPU (`bf16`) |
| *Ансамбль учителів `v22` (`0.65` + `0.35`)* | *Дистиляція* | *`766.8M`* | ***`99.00%`*** | ***`100.00%`*** | *`99.27%`* | ***`100.00%`*** | ***`95.15%`*** | ***`99.98%`*** | *`99.55%`* | *`99.16%`* | ***`99.58%`*** | *GPU (`bf16`)* |
| *`lilstressor-uk v21` (попередній реліз)* | *Legacy `v21`* | *`22.61M`* | *`94.93%`* | *`99.12%`* | *`98.44%`* | *`98.45%`* | *`73.94%`* | *`99.88%`* | *`97.95%`* | *`100.00%`* | *`99.09%`* | *`25.0 / 13.9 ms`* |
| *`lilstressor-uk v17` (базовий прод)* | *Legacy `v17`* | *`22.61M`* | *`90.15%`* | *`97.31%`* | *`95.57%`* | *`98.45%`* | *`53.33%`* | *`99.57%`* | *`95.23%`* | *`99.16%`* | *`97.55%`* | — |
| *[`xlmr-large-uk-stressor`](https://huggingface.co/skypro1111/xlmr-large-uk-stressor) (v1.0)* | *Archived `v16`* | *`560M`* | *`93.59%`* | *`99.16%`* | *`97.40%`* | *`99.07%`* | *`74.55%`* | *`99.48%`* | *`92.27%`* | *`96.20%`* | — | *GPU (`bf16`)* |
| *[`lapa-12b-uk-stressor-lora`](https://huggingface.co/skypro1111/lapa-12b-uk-stressor-lora) (v1.0)* | *Archived `v16`* | *`12B`* | *`93.69%`* | *`97.88%`* | *`97.08%`* | *`99.38%`* | *`78.79%`* | *`99.51%`* | *`90.45%`* | *`98.31%`* | — | *GPU (NF4)* |

### 2. `UNLP 2025` Ukrainian Word Stress Benchmark (1 026 речень)

| Модель | Парам. | **Official Macro-F1** | **PR#3 Macro-F1** | Heteronym Acc | Unambiguous Acc |
|---|---:|---:|---:|---:|---:|
| **[`lilstressor-uk-discdepth`](https://huggingface.co/skypro1111/lilstressor-uk-discdepth) (`12L` / `ee0.05` / `8L_fast`)** ★ | `23.28M` | **`83.00%`** | **`89.21%`** | **`93.57%`** | `99.46%` *(8L: `99.48%`)* |
| **[`lilstressor-uk`](https://huggingface.co/skypro1111/lilstressor-uk) (Dense 8L `v22_pure`)** | `22.61M` | `81.36%` | `87.46%` | `93.13%` | **`99.55%`** |
| **[`modern-liberta-large-uk-stressor`](https://huggingface.co/skypro1111/modern-liberta-large-uk-stressor) (`v22`)** | `410.1M` | `82.41%` | — | `94.00%` | `99.61%` |
| **[`roberta-wechsel-large-uk-stressor`](https://huggingface.co/skypro1111/roberta-wechsel-large-uk-stressor) (`v22`)** | `356.7M` | `82.71%` | — | `94.00%` | `99.48%` |
| *Ансамбль учителів `v22` (`0.65` + `0.35`)* | *`766.8M`* | *`82.72%`* | — | *`94.00%`* | *`99.61%`* |
| *`lilstressor-uk v21` (попередній реліз)* | *`22.61M`* | *`78.63%`* | *`84.88%`* | *`92.37%`* | *`99.55%`* |
| *`lilstressor-uk v17` (базовий прод)* | *`22.61M`* | *`80.94%`* | *`87.44%`* | *`92.91%`* | *`99.46%`* |
| *[`xlmr-large-uk-stressor`](https://huggingface.co/skypro1111/xlmr-large-uk-stressor) (Archived `v16`)* | *`560M`* | *`84.85%`* | *`90.90%`* | *`94.44%`* | *`99.24%`* |
| *[`lapa-12b-uk-stressor-lora`](https://huggingface.co/skypro1111/lapa-12b-uk-stressor-lora) (Archived `v16`)* | *`12B`* | *`82.79%`* | *`88.95%`* | *`94.11%`* | *`99.25%`* |

---

## Архітектура (`SentenceTopicBus` + Recurrent Depth `12L`)

```text
UTF-8 текст → CharWordEncoder + HashNgramEmbedder → WordFuse (d_model=384)
  └──► Stem: шари [L0, L1] (DiffRoPE + LocalConv + SwiGLU)
         └──► Прохід 1: середні шари [L2, L3, L4, L5] ──► SentenceTopicBus (word→sent→word, 0.25M)
                ├──► [Швидкий вихід 8L_fast: model.onnx] ──► Tail [L6, L7] ──► StressHead
                └──► [Рекурентний прохід 2: model_12l.onnx / ee0.05]
                       gated injection (mid_loop_gate + mid_loop_embed)
                       → ті самі ваги [L2..L5] + SentenceTopicBus
                       → residual update (tanh(mid_loop_alpha)) → Tail [L6, L7] → StressHead
```

1. **`SentenceTopicBus` (~0.25M параметрів, 100% ONNX-сумісний без додаткових входів):** автоматично знаходить межі речень за пунктуацією (`. ! ? …`), пулить кожне речення у компактний вектор теми (`d_bus=192`), виконує двонаправлену sentence-to-sentence увагу (≤8 речень) і повертає тему абзацу в кожне слово через навчуваний гейт (`bus_scale_max = 0.284`).
2. **Weight-tied рекурентні середні шари `[L2..L5] × 2`:** 12 ефективних шарів глибини без роздування моделі (`mid_loop_alpha_mean = 0.664`, max `0.933`).
3. **Адаптивний ентропійний ранній вихід (`early_exit_entropy=0.05`):** у PyTorch направляє на 12L лише `16.6%` найскладніших абзаців, досягаючи повної якості `12L` (`96.36%` UKSB / `83.00%` UNLP).

---

## Цитування та ліцензія

- **Код:** `MIT` ([LICENSE](LICENSE)) · **Ваги:** `Apache-2.0` (`skypro1111/lilstressor-uk-discdepth`)

```bibtex
@misc{kravchenko2026lilstressordiscdepth,
  author = {Kravchenko, Serhii},
  title  = {lilstressor-uk-discdepth: Discourse-Bus and Recurrent-Depth Architecture for Compact Ukrainian Word Stress},
  year   = {2026},
  url    = {https://github.com/skypro1111/lilstressor-uk-discdepth}
}
```
