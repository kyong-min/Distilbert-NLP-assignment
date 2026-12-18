import torch
from torch.utils.data import DataLoader
from transformers import DistilBertForSequenceClassification
from datasets import load_dataset
from sklearn.metrics import accuracy_score, classification_report
from tqdm import tqdm

import config
from dataset import IMDBDataset
from train import get_device


def main():
    device = get_device()
    print(f"Using device: {device}")

    test_split = load_dataset("imdb")["test"].shuffle(seed=42).select(range(config.TEST_SIZE))
    test_dataset = IMDBDataset(test_split["text"], test_split["label"])
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE)

    model = DistilBertForSequenceClassification.from_pretrained(config.BEST_MODEL_PATH)
    model.to(device)
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="test"):
            batch = {k: v.to(device) for k, v in batch.items()}
            preds = torch.argmax(model(**batch).logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(batch["labels"].cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    print(f"\nTest Accuracy: {acc:.4f}")
    print(classification_report(all_labels, all_preds, target_names=["negative", "positive"]))


if __name__ == "__main__":
    main()
