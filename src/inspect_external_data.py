from datasets import load_dataset
import pandas as pd

print("Loading external emotion dataset...")

dataset = load_dataset(
    "shreyaspullehf/emotion-dataset-20-emotions"
)

print("\nDATASET SPLITS:")
print(dataset)

df = dataset["train"].to_pandas()

print("\nCOLUMNS:")
print(df.columns.tolist())

print("\nTOTAL ROWS:", len(df))

print("\nEMOTION DISTRIBUTION:")
print(df["emotion"].value_counts())

print("\nDUPLICATE SENTENCES:")
print(df["sentence"].duplicated().sum())

missing_labels = [
    "anxiety", "envy", "frustration", "guilt",
    "happiness", "jealousy", "loneliness", "regret", "shame"
]

print("\nSAMPLES OF TARGET MISSING EMOTIONS:")

for label in missing_labels:
    samples = df[df["emotion"] == label]

    print(f"\n{label.upper()} - {len(samples)} samples")

    for text in samples["sentence"].head(3):
        print("-", text)

print("\nEXTERNAL DATASET INSPECTION COMPLETED!")
