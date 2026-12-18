# DistilBERT Sentiment Classification

IMDB 영화 리뷰 데이터셋으로 DistilBERT를 fine-tuning해 감정(긍/부정)을 분류하는 프로젝트입니다.

---

## Model & Config

| 항목 | 값 |
|------|-----|
| Base model | `distilbert-base-uncased-finetuned-sst-2-english` |
| Optimizer | AdamW (`lr=2e-5`, `weight_decay=0.01`) |
| Scheduler | Linear warmup (10%) + decay |
| Max token length | 256 |
| Batch size | 16 |
| Max epochs | 5 (early stopping, patience=2) |
| Gradient clipping | 1.0 |

---

## Dataset

- Source: [IMDB Dataset](https://ai.stanford.edu/~amaas/data/sentiment/)
- Train: 22,500 / Val: 2,500 / Test: 5,000
- HTML 태그 전처리 적용 (`<br />` 등 제거)
- Labels: `positive` → 1, `negative` → 0

---

## How to Run

```bash
pip install -r requirements.txt
python train.py
```

IMDB 데이터셋은 HuggingFace `datasets` 라이브러리로 자동 다운로드됩니다.
학습 완료 후 best model이 `best_model/` 에 저장됩니다.

---

## Results

Early stopping triggered at epoch 4 (best: epoch 2).

| 항목 | 값 |
|------|-----|
| Best Val Accuracy | **0.9140** |
| Test Accuracy | **0.9188** |
| Negative F1 | 0.92 |
| Positive F1 | 0.92 |
| Epochs run | 4 / 5 (early stopped) |

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| negative | 0.91 | 0.93 | 0.92 | 2,494 |
| positive | 0.93 | 0.91 | 0.92 | 2,506 |
| **accuracy** | | | **0.92** | 5,000 |

---

## Experiment Log

| 날짜 | Test Acc | 주요 변경사항 |
|------|----------|-------------|
| 2025-06 | 0.8659 | 베이스라인 — `distilbert-base-uncased`, 1 epoch, train 5k, lr=5e-5, 스케줄러 없음 (NLP 과제) |
| 2026-12-18 | **0.9188** | pretrained sst-2 모델, 4 epoch (early stop), train 22.5k, lr=2e-5 + warmup, grad clip, weight decay, HTML 전처리 |

---

## Project Structure

```
├── config.py        # 하이퍼파라미터
├── dataset.py       # IMDBDataset + 전처리
├── train.py         # 학습 / 평가
└── requirements.txt
```
