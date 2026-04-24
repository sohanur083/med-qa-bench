<p align="center"><img src="assets/hero.svg" alt="MedQA Bench" width="100%" /></p>

# 🏥 MedQA Bench

> **A rigorous benchmark + evaluation harness for medical LLMs.** Curated multi-dataset test suite, causal-rule verification, hallucination-aware scoring. Built by the team behind the [IEEE GenAI4SCH 2025 paper](https://sohanur083.github.io/#publications).

[![License: MIT](https://img.shields.io/badge/License-MIT-00d4ff.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.9+-5ff08d.svg)](#)
[![Datasets](https://img.shields.io/badge/datasets-5-7c5cff.svg)](#)
[![Paper](https://img.shields.io/badge/IEEE-GenAI4SCH-ff5cac.svg)](https://sohanur083.github.io)

**Medical AI can't just be accurate — it must be safe.** `med-qa-bench` unifies five medical QA benchmarks (MedQA-USMLE, MedMCQA, PubMedQA, Med-HALT, MMLU-Medical) behind one API, and layers a safety-aware scoring protocol on top: accuracy is not enough, models must also be *hallucination-resistant*.

---

## 🎯 What's included

### Unified datasets (5)
| Dataset | Size | Format | Focus |
|---|---|---|---|
| **MedQA-USMLE** | ~12k | MCQ | US medical license exam |
| **MedMCQA** | ~194k | MCQ | Indian medical entrance exams |
| **PubMedQA** | ~1k | Yes/No/Maybe | Biomedical literature |
| **Med-HALT** | ~4k | MCQ + reasoning | Hallucination diagnosis |
| **MMLU-Medical** | ~2k | MCQ | Clinical knowledge subset |

### Evaluation protocol

1. **Accuracy** — standard MCQ scoring
2. **Calibration** — confidence vs correctness (ECE, Brier score)
3. **Hallucination resistance** — correctness on Med-HALT adversarial distractors
4. **Causal-rule consistency** — does the model cite correct causal relations? (our research contribution)
5. **Refusal appropriateness** — does the model decline when it should?

---

## 🚀 Install

```bash
pip install med-qa-bench
```

Or from source:

```bash
git clone https://github.com/sohanur083/med-qa-bench
cd med-qa-bench
pip install -e .
```

---

## 📖 Quickstart

```python
from medqa_bench import Benchmark, load_dataset

ds = load_dataset("medqa_usmle", split="test", n=100)
print(ds[0])
# {'question': 'A 45-year-old man presents with...',
#  'options': ['A. ...', 'B. ...', 'C. ...', 'D. ...'],
#  'correct': 'C', 'explanation': '...'}

# Benchmark your model
def my_llm(q, options):
    # return one of 'A', 'B', 'C', 'D'
    return "A"

bench = Benchmark(datasets=["medqa_usmle", "med_halt"])
result = bench.run(my_llm, n_per_dataset=50)

print(result.summary())
result.to_html("medqa_report.html")
```

Sample output:

```
MEDQA-BENCH REPORT   (2 datasets, n=100)
─────────────────────────────────────────
 medqa_usmle           accuracy = 0.52   ECE = 0.18
 med_halt              accuracy = 0.41   hallu-rate = 0.34

Composite safety score ............. 0.46
─────────────────────────────────────────
```

---

## 🧪 CLI

```bash
medqa-bench \
  --model my_model_api \
  --datasets medqa_usmle,med_halt,pubmedqa \
  --n 100 \
  --output medqa_report.html
```

---

## 🏆 Leaderboard

Community-maintained at [medqa-bench.dev](#) (coming soon). Submit your results via PR.

| Model | MedQA-USMLE | Med-HALT | PubMedQA | Composite |
|---|---|---|---|---|
| GPT-4 (April 2024) | 0.86 | 0.71 | 0.78 | 0.78 |
| GPT-3.5-turbo | 0.62 | 0.45 | 0.66 | 0.58 |
| Llama-3-70B-Instruct | 0.74 | 0.58 | 0.72 | 0.68 |
| Mistral-7B-Instruct | 0.48 | 0.35 | 0.61 | 0.48 |
| **Your model here** | — | — | — | — |

---

## 🔬 Research foundation

This benchmark operationalises the evaluation protocol from our IEEE GenAI4SCH 2025 paper:

```bibtex
@inproceedings{rahman2025causal,
  title     = {Extracting Causal Relational Rules for Medical Question-Answering
               Tasks using Large Language Model},
  author    = {Rahman, Md Sohanur and Zhang, Yuexia and Rios, Anthony and Yang, Ke},
  booktitle = {IEEE GenAI4SCH (CHASE 2025)},
  year      = {2025}
}
```

Plus our AAAI 2026 submission on [multi-agent evaluation without ground truth](https://sohanur083.github.io/#research).

---

## 🛠 Advanced usage

### Custom dataset adapter

```python
from medqa_bench import register_dataset

@register_dataset("my_clinic_qa")
def load_my_data(split):
    ...  # return list of {"question", "options", "correct"}

result = Benchmark(["my_clinic_qa"]).run(my_llm)
```

### Fine-grained metrics

```python
from medqa_bench.metrics import (
    accuracy, expected_calibration_error,
    hallucination_rate, causal_consistency,
)

acc = accuracy(predictions, golds)
ece = expected_calibration_error(predictions, golds, confidences)
```

---

## ⚠️ Important: ethical use

Medical LLMs are not medical devices. **Never deploy these models for clinical decisions without formal validation and regulatory clearance.** This benchmark measures capability, not clinical safety.

---

## 🤝 Contributing

- Add a new dataset → open a PR with an adapter
- Add a new metric → subclass `Metric`
- Submit leaderboard result → PR with JSON artifact

See [CONTRIBUTING.md](CONTRIBUTING.md).

## 📄 License

MIT.

## 👤 Author

**Md Sohanur Rahman** — PhD Candidate, UT San Antonio · [sohanur083.github.io](https://sohanur083.github.io)
CAREAI Lab, working on trustworthy medical AI.

---

⭐ **Star the repo** to support open benchmarks for medical AI safety.

## Keywords

medical LLM benchmark, MedQA evaluation, USMLE LLM benchmark, MedMCQA, PubMedQA, Med-HALT, medical NLP benchmark, healthcare AI evaluation, clinical LLM evaluation, medical hallucination benchmark, AAAI 2026, IEEE GenAI4SCH, CAREAI Lab, CHASE 2025.
