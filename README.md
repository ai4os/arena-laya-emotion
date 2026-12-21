# Comparison of Laya fine-tuning on the emotion dataset

Classify the emotion of a text (6 classes) with `dair-ai/emotion`, before and after fine-tuning [Laya System 1 decision model](https://github.com/NandhaKishorM/laya).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
cd emotion-laya-fine-tuning
python prepare_data.py                                          # 1. get data
python evaluate.py --model convaiinnovations/laya --name baseline   # 2. baseline accuracy
python finetune.py --out ./laya-emotion                         # 3. fine-tune
python evaluate.py --model ./laya-emotion --name finetuned      # 4. same test, fine-tuned
python compare.py results/baseline.json results/finetuned.json  # 5. compare
```

## Quick test first 

```bash
python prepare_data.py --train-size 2000 --out-dir data_small
python finetune.py --data data_small/train.jsonl --eval-data data_small/validation.jsonl --epochs 1 --out ./laya-pilot
python evaluate.py --model ./laya-pilot --name pilot
```

## Results

Evaluation before and after fine-tuning:

| Metric | Before | After | Delta |
|---|---:|---:|---:|
| Accuracy | 0.5875 | 0.9375 | +0.3500 |
| Loss | 1.5745 | 0.2524 | -1.3221 |
| ECE | 0.2496 | 0.0111 | -0.2385 |
| Brier (multi-class) | 0.6456 | 0.1067 | -0.5389 |
| Brier (top-1) | 0.2802 | 0.0517 | -0.2285 |
| Mean confidence | 0.8371 | 0.9469 | +0.1098 |

| Per-class F1 | Baseline | Finetuned | Delta |
|---|---:|---:|---:|
| Sadness | 0.615 | 0.967 | +0.352 |
| Joy | 0.728 | 0.951 | +0.223 |
| Love | 0.292 | 0.818 | +0.526 |
| Anger | 0.433 | 0.924 | +0.490 |
| Fear | 0.391 | 0.896 | +0.505 |
| Surprise | 0.291 | 0.724 | +0.433 |

## Funding and acknowledgments
This work is funded by European Union through the EOSC-ARENA project (Horizon Europe) under Grant number [101292597](https://cordis.europa.eu/project/id/101292597).
<p>
<img align="center" width="250" src="https://raw.githubusercontent.com/AI4EOSC/.github/ai4eosc/profile/EN-Funded.jpg">
<img align="center" width="300" src="https://ai4eosc.eu/_astro/arena_logo_white.CRdi1OPK.png">
<p>
