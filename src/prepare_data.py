from datasets import load_dataset
import pandas as pd

print("Loading GoEmotions...")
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

records = []

for comment_id, group in df.groupby("id"):
    if len(group) < 3:
        continue

    if group["example_very_unclear"].any():
        continue

    required_votes = len(group) // 2 + 1

    selected = [
        label for label in labels
        if int(group[label].sum()) >= required_votes
    ]

    if selected:
        records.append({
            "id": comment_id,
            "text": group.iloc[0]["text"],
            "labels": "|".join(selected)
        })

result = pd.DataFrame(records)

output = "dataset/goemotions_clean.csv"
result.to_csv(output, index=False, encoding="utf-8-sig")

print("\nDATA SAVED SUCCESSFULLY!")
print("Accepted comments:", len(result))
print("Saved to:", output)
