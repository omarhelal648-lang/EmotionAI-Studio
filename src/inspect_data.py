from datasets import load_dataset
import pandas as pd

print("Loading dataset...")
dataset = load_dataset("mrm8488/goemotions")

df = dataset["train"].to_pandas()

label_columns = [
    "admiration", "amusement", "anger", "annoyance",
    "approval", "caring", "confusion", "curiosity",
    "desire", "disappointment", "disapproval", "disgust",
    "embarrassment", "excitement", "fear", "gratitude",
    "grief", "joy", "love", "nervousness",
    "optimism", "pride", "realization", "relief",
    "remorse", "sadness", "surprise", "neutral"
]

print("\n========== DATASET SUMMARY ==========")
print("Total rows:", len(df))
print("Unique comments:", df["id"].nunique())
print("Unique texts:", df["text"].nunique())

print("\n========== RATERS PER COMMENT ==========")
print(df.groupby("id").size().value_counts().sort_index())

print("\n========== LABEL COUNTS ==========")
print(df[label_columns].sum().sort_values(ascending=False))

print("\n========== SAMPLE REPEATED COMMENT ==========")
repeated = df[df.duplicated("id", keep=False)]

if len(repeated):
    sample_id = repeated.iloc[0]["id"]
    sample = repeated[repeated["id"] == sample_id]

    print("Comment:", sample.iloc[0]["text"])
    print("Number of ratings:", len(sample))

    for _, row in sample.iterrows():
        emotions = [label for label in label_columns if row[label] == 1]
        print("Rater:", row["rater_id"], "| Labels:", emotions)

print("\nINSPECTION COMPLETED!")
