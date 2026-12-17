import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
DATASET_DIR.mkdir(exist_ok=True)

labels = [
    "Joy", "Happiness", "Love", "Excitement",
    "Gratitude", "Optimism", "Pride", "Relief",
    "Admiration", "Amusement", "Approval", "Caring",
    "Desire", "Curiosity", "Surprise", "Confusion",
    "Realization", "Disapproval", "Disappointment", "Frustration",
    "Anxiety", "Fear", "Sadness", "Loneliness",
    "Grief", "Anger", "Annoyance", "Disgust",
    "Shame", "Guilt", "Embarrassment", "Regret",
    "Jealousy", "Envy", "Nervousness", "Neutral"
]

pd.DataFrame({
    "label_id": range(len(labels)),
    "label": labels
}).to_csv(DATASET_DIR / "labels.csv", index=False)

pd.DataFrame(columns=["text", "label"]).to_csv(
    DATASET_DIR / "train.csv", index=False
)

pd.DataFrame(columns=["text", "label"]).to_csv(
    DATASET_DIR / "test.csv", index=False
)

print("Dataset structure created successfully!")
print("Number of classes:", len(labels))
print("Files saved in:", DATASET_DIR)
