import pandas as pd

df = pd.read_csv("dataset/goemotions_deduplicated.csv")

label_counts = df["labels"].fillna("").apply(
    lambda x: len(x.split("|")) if x else 0
)

print("TOTAL UNIQUE TEXTS:", len(df))
print("\nLABELS PER TEXT:")
print(label_counts.value_counts().sort_index())

print("\nSAMPLE MULTI-LABEL TEXTS:")
samples = df[label_counts > 1].head(10)

for _, row in samples.iterrows():
    print("\nTEXT:", row["text"])
    print("LABELS:", row["labels"])
