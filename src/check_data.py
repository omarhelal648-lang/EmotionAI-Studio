import pandas as pd

df = pd.read_csv("dataset/goemotions_clean.csv")

print("========== DATA QUALITY REPORT ==========")
print("Total rows:", len(df))
print("Empty texts:", df["text"].isna().sum())
print("Duplicate IDs:", df["id"].duplicated().sum())
print("Duplicate texts:", df["text"].duplicated().sum())

print("\n========== LABEL DISTRIBUTION ==========")

counts = {}

for value in df["labels"].dropna():
    for label in value.split("|"):
        counts[label] = counts.get(label, 0) + 1

for label, count in sorted(counts.items(), key=lambda x: -x[1]):
    print(f"{label:20} {count}")

print("\nMulti-label comments:", 
      (df["labels"].str.contains(r"\|", na=False)).sum())

print("\nDATA QUALITY CHECK COMPLETED!")
