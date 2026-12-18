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
```

`data/` 폴더에 `IMDB Dataset.csv` 를 넣고:

```bash
python train.py
```

학습 완료 후 best model이 `best_model/` 에 저장됩니다.

---

## Results

> 실행 후 업데이트 예정

| 항목 | 값 |
|------|-----|
| Test Accuracy | TBD |
| Negative F1 | TBD |
| Positive F1 | TBD |
| Epochs run | TBD |

---

## Project Structure

```
├── config.py        # 하이퍼파라미터
├── dataset.py       # IMDBDataset + 전처리
├── train.py         # 학습 / 평가
├── requirements.txt
└── data/
    └── IMDB Dataset.csv
```
