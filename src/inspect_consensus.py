from datasets import load_dataset
import pandas as pd
import math

df = load_dataset("mrm8488/goemotions")["train"].to_pandas()

labels = [
    "admiration", "amusement", "anger", "annoyance",
    "approval", "caring", "confusion", "curiosity",
    "desire", "disappointment", "disapproval", "disgust",
    "embarrassment", "excitement", "fear", "gratitude",
    "grief", "joy", "love", "nervousness",
    "optimism", "pride", "realization", "relief",
    "remorse", "sadness", "surprise", "neutral"
]

results = []

for comment_id, group in df.groupby("id"):
    if len(group) < 3:
        continue

    if group["example_very_unclear"].any():
        continue

    required_votes = len(group) // 2 + 1
    selected = []

    for label in labels:
        votes = int(group[label].sum())

        if votes >= required_votes:
            selected.append(label)

    if selected:
        results.append({
            "id": comment_id,
            "text": group.iloc[0]["text"],
            "ratings": len(group),
            "labels": selected
        })

result_df = pd.DataFrame(results)

print("\n========== CONSENSUS RESULTS ==========")
print("Accepted comments:", len(result_df))

if len(result_df):
    print("\nLabel distribution:")

    counts = {}
    for selected in result_df["labels"]:
        for label in selected:
            counts[label] = counts.get(label, 0) + 1

    for label, count in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"{label:20} {count}")

    print("\nFirst 10 accepted examples:")
    for _, row in result_df.head(10).iterrows():
        print("\nText:", row["text"])
        print("Labels:", row["labels"])

print("\nCONSENSUS INSPECTION COMPLETED!")
