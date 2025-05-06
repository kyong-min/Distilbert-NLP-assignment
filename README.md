# DistilBERT Sentiment Classification – NLP Course Assignment

This project is a sentiment classification task using the [DistilBERT](https://huggingface.co/distilbert-base-uncased) transformer model. It was created as part of an NLP course assignment by a 3rd-year undergraduate majoring in Artificial Intelligence and Computer Science.

---

## Project Description

Using a subset of the IMDB Movie Reviews dataset, this notebook fine-tunes DistilBERT to classify reviews as **positive** or **negative**.

The dataset is tokenized with the `DistilBertTokenizerFast`, trained on a small batch for demonstration, and evaluated with standard metrics like accuracy and F1-score.

---

## Dataset

- Source: [IMDB Dataset](https://ai.stanford.edu/~amaas/data/sentiment/)
- Used 5,000 samples for training and 1,000 for testing.
- Labels:
  - `positive` → 1
  - `negative` → 0

---

##  Model & Tools

- Model: `distilbert-base-uncased` (HuggingFace Transformers)
- Optimizer: AdamW (`lr=5e-5`)
- Max token length: 256
- Batch size: 16
- Epochs: 1 (due to runtime limitations)

---

##  How to Run

1. Open with **Google Colab**
2. Mount Google Drive and upload `IMDB Dataset.csv`
3. Run all cells :)

---

##  Results

Below are the evaluation results after fine-tuning DistilBERT for one epoch using 5,000 training samples and 1,000 test samples from the IMDB dataset.

Accuracy: 0.8658658658658659

           precision    recall  f1-score   support

negative       0.85      0.88      0.87       496
positive       0.88      0.85      0.86       503

accuracy                           0.87       999
macro avg      0.87      0.87      0.87       999
weighted avg   0.87      0.87      0.87       999




