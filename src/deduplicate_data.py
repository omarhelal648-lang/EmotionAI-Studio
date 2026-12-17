import pandas as pd

input_file = "dataset/goemotions_clean.csv"
output_file = "dataset/goemotions_deduplicated.csv"

df = pd.read_csv(input_file)

df["text"] = df["text"].fillna("").str.strip()

def merge_labels(series):
    labels = set()

    for value in series.dropna():
        labels.update(value.split("|"))

    return "|".join(sorted(labels))

clean = (
    df[df["text"] != ""]
    .groupby("text", as_index=False)
    .agg({
        "id": "first",
        "labels": merge_labels
    })
)

clean.to_csv(output_file, index=False, encoding="utf-8-sig")

print("DEDUPLICATION COMPLETED!")
print("Before:", len(df))
print("After:", len(clean))
print("Removed:", len(df) - len(clean))
print("Saved:", output_file)
