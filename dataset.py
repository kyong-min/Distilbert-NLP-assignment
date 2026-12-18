import re
import torch
from torch.utils.data import Dataset
from transformers import DistilBertTokenizerFast
import config


tokenizer = DistilBertTokenizerFast.from_pretrained(config.MODEL_NAME)


def clean_text(text):
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


class IMDBDataset(Dataset):
    def __init__(self, texts, labels):
        texts = [clean_text(t) for t in texts]
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=config.MAX_LENGTH,
        )
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)
