import torch
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import (
    DistilBertForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from datasets import load_dataset
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from tqdm import tqdm

import config
from dataset import IMDBDataset


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_data():
    raw = load_dataset("imdb")

    train_texts = raw["train"]["text"][: config.TRAIN_SIZE]
    train_labels = raw["train"]["label"][: config.TRAIN_SIZE]

    # test split은 label 순서로 정렬되어 있어 셔플 후 슬라이싱
    test_split = raw["test"].shuffle(seed=42).select(range(config.TEST_SIZE))
    test_texts = test_split["text"]
    test_labels = test_split["label"]

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        train_texts,
        train_labels,
        test_size=config.VAL_RATIO,
        random_state=42,
        stratify=train_labels,
    )

    train_dataset = IMDBDataset(train_texts, train_labels)
    val_dataset = IMDBDataset(val_texts, val_labels)
    test_dataset = IMDBDataset(test_texts, test_labels)

    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE)

    print(
        f"Data split — train: {len(train_dataset)}, "
        f"val: {len(val_dataset)}, test: {len(test_dataset)}"
    )
    return train_loader, val_loader, test_loader


def train_epoch(model, loader, optimizer, scheduler, device, scaler):
    model.train()
    total_loss = 0
    use_amp = device.type == "cuda"
    for batch in tqdm(loader, desc="  train"):
        batch = {k: v.to(device) for k, v in batch.items()}
        with autocast(device_type=device.type, enabled=use_amp):
            outputs = model(**batch)
            loss = outputs.loss
        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.MAX_GRAD_NORM)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.MAX_GRAD_NORM)
            optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader, device, desc="  eval"):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc=desc):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(batch["labels"].cpu().numpy())
    return all_labels, all_preds


def main():
    device = get_device()
    print(f"Using device: {device}\n")

    train_loader, val_loader, test_loader = load_data()

    model = DistilBertForSequenceClassification.from_pretrained(config.MODEL_NAME)
    model.to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )

    total_steps = len(train_loader) * config.EPOCHS
    warmup_steps = int(total_steps * config.WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    scaler = GradScaler(enabled=(device.type == "cuda"))
    best_val_acc = 0.0
    no_improve = 0

    for epoch in range(config.EPOCHS):
        print(f"\nEpoch {epoch + 1}/{config.EPOCHS}")

        avg_loss = train_epoch(model, train_loader, optimizer, scheduler, device, scaler)

        val_labels, val_preds = evaluate(model, val_loader, device, desc="  val")
        val_acc = accuracy_score(val_labels, val_preds)
        print(f"  loss: {avg_loss:.4f}  |  val_acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            no_improve = 0
            model.save_pretrained(config.BEST_MODEL_PATH)
            print(f"  → best model saved (val_acc: {best_val_acc:.4f})")
        else:
            no_improve += 1
            print(f"  → no improvement ({no_improve}/{config.EARLY_STOP_PATIENCE})")
            if no_improve >= config.EARLY_STOP_PATIENCE:
                print("  Early stopping triggered.")
                break

    # best model로 최종 테스트
    print(f"\nLoading best model from '{config.BEST_MODEL_PATH}'...")
    model = DistilBertForSequenceClassification.from_pretrained(config.BEST_MODEL_PATH)
    model.to(device)

    test_labels, test_preds = evaluate(model, test_loader, device, desc="  test")
    acc = accuracy_score(test_labels, test_preds)
    print(f"\nTest Accuracy: {acc:.4f}")
    print(classification_report(test_labels, test_preds, target_names=["negative", "positive"]))


if __name__ == "__main__":
    main()
