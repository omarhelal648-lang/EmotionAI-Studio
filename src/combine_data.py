import pandas as pd
from datasets import load_dataset

print("Loading datasets...")

go = pd.read_csv("dataset/goemotions_deduplicated.csv")

external = load_dataset(
    "shreyaspullehf/emotion-dataset-20-emotions"
)["train"].to_pandas()

external = external.rename(columns={
    "sentence": "text"
})

external = external[["text", "emotion"]].copy()

external["text"] = external["text"].fillna("").str.strip()
external["labels"] = external["emotion"].str.lower()

external = external[["text", "labels"]]

go = go[["text", "labels"]].copy()

go["text"] = go["text"].fillna("").str.strip()
go["labels"] = go["labels"].fillna("").str.lower()

external = external[external["text"] != ""]

combined = pd.concat(
    [go, external],
    ignore_index=True
)

combined = combined.drop_duplicates(
    subset=["text"],
    keep="first"
)

combined = combined.reset_index(drop=True)

combined.to_csv(
    "dataset/combined_dataset.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nDATASET COMBINED!")
print("Total samples:", len(combined))
print("Saved: dataset/combined_dataset.csv")
print("\nLabel distribution:")
print(combined["labels"].value_counts())
