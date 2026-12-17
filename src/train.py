import os
import json
import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score
from tqdm import tqdm

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 128
BATCH_SIZE = 8
EPOCHS = 1
LEARNING_RATE = 2e-5

LABELS = [
    "joy", "happiness", "love", "excitement", "gratitude",
    "optimism", "pride", "relief", "admiration", "amusement",
    "approval", "caring", "desire", "curiosity", "surprise",
    "confusion", "realization", "disapproval", "disappointment",
    "frustration", "anxiety", "fear", "sadness", "loneliness",
    "grief", "anger", "annoyance", "disgust", "shame", "guilt",
    "embarrassment", "regret", "jealousy", "envy", "nervousness",
    "neutral"
]

LABEL2ID = {label: i for i, label in enumerate(LABELS)}

os.makedirs("results/best_model", exist_ok=True)

print("Loading datasets...")

train_df = pd.read_csv("dataset/train.csv")
val_df = pd.read_csv("dataset/validation.csv")

# Reduce training data for CPU testing
train_df = train_df.sample(
    n=min(20000, len(train_df)),
    random_state=42
).reset_index(drop=True)

print("Reduced training samples:", len(train_df))
train_df = train_df.dropna(subset=["text", "labels"])
val_df = val_df.dropna(subset=["text", "labels"])

def encode_labels(value):
    vector = np.zeros(len(LABELS), dtype=np.float32)

    for label in str(value).split("|"):
        label = label.strip().lower()

        if label in LABEL2ID:
            vector[LABEL2ID[label]] = 1.0

    return vector

class EmotionDataset(Dataset):
    def __init__(self, dataframe, tokenizer):
        texts = dataframe["text"].astype(str).tolist()

        print("Tokenizing", len(texts), "samples...")

        encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]

        self.labels = torch.tensor(
            np.stack(dataframe["labels"].apply(encode_labels).values),
            dtype=torch.float32
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return (
            self.input_ids[index],
            self.attention_mask[index],
            self.labels[index]
        )

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

train_dataset = EmotionDataset(train_df, tokenizer)
val_dataset = EmotionDataset(val_df, tokenizer)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("\nLoading DistilBERT model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(LABELS),
    problem_type="multi_label_classification",
    id2label={i: label for i, label in enumerate(LABELS)},
    label2id=LABEL2ID
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

criterion = torch.nn.BCEWithLogitsLoss()

best_f1 = -1.0

print("\nTRAINING STARTED!")
print("Device:", device)
print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))
print("Labels:", len(LABELS))

for epoch in range(EPOCHS):

    model.train()
    total_loss = 0

    progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}")

    for input_ids, attention_mask, targets in progress:

        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        loss = criterion(outputs.logits, targets)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total_loss += loss.item()
        progress.set_postfix(loss=f"{loss.item():.4f}")

    average_loss = total_loss / len(train_loader)

    print("\nTraining Loss:", round(average_loss, 4))

    model.eval()

    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for input_ids, attention_mask, targets in tqdm(
            val_loader,
            desc="Validation"
        ):

            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            probabilities = torch.sigmoid(outputs.logits)

            predictions = (probabilities >= 0.5).cpu().numpy()

            all_predictions.extend(predictions)
            all_targets.extend(targets.numpy())

    val_f1 = f1_score(
        np.array(all_targets),
        np.array(all_predictions),
        average="micro",
        zero_division=0
    )

    print("Validation Micro F1:", round(val_f1, 4))

    if val_f1 > best_f1:
        best_f1 = val_f1

        model.save_pretrained("results/best_model")
        tokenizer.save_pretrained("results/best_model")

        with open("results/best_model/labels.json", "w") as file:
            json.dump(LABELS, file, indent=4)

        print("BEST MODEL SAVED!")

print("\nTRAINING COMPLETED!")
print("Best Validation Micro F1:", round(best_f1, 4))
print("Model location: results/best_model")
