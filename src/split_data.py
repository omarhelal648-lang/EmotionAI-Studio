import pandas as pd
from sklearn.model_selection import train_test_split

INPUT_FILE = "dataset/combined_dataset.csv"

TARGET_LABELS = {
    "joy", "happiness", "love", "excitement", "gratitude",
    "optimism", "pride", "relief", "admiration", "amusement",
    "approval", "caring", "desire", "curiosity", "surprise",
    "confusion", "realization", "disapproval", "disappointment",
    "frustration", "anxiety", "fear", "sadness", "loneliness",
    "grief", "anger", "annoyance", "disgust", "shame", "guilt",
    "embarrassment", "regret", "jealousy", "envy", "nervousness",
    "neutral"
}

print("Loading combined dataset...")

df = pd.read_csv(INPUT_FILE)

df["text"] = df["text"].fillna("").str.strip()
df["labels"] = df["labels"].fillna("").str.lower()

def clean_labels(value):
    labels = set(value.split("|"))
    labels = labels.intersection(TARGET_LABELS)
    return "|".join(sorted(labels))

df["labels"] = df["labels"].apply(clean_labels)

df = df[
    (df["text"] != "") &
    (df["labels"] != "")
].copy()

df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

print("Usable samples:", len(df))

train_df, temp_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    shuffle=True
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    shuffle=True
)

train_df.to_csv("dataset/train.csv", index=False, encoding="utf-8-sig")
val_df.to_csv("dataset/validation.csv", index=False, encoding="utf-8-sig")
test_df.to_csv("dataset/test.csv", index=False, encoding="utf-8-sig")

print("\nDATA SPLIT COMPLETED!")
print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))

print("\nLABEL COUNTS:")
for label in sorted(TARGET_LABELS):
    train_count = train_df["labels"].apply(
        lambda x: label in x.split("|")
    ).sum()

    val_count = val_df["labels"].apply(
        lambda x: label in x.split("|")
    ).sum()

    test_count = test_df["labels"].apply(
        lambda x: label in x.split("|")
    ).sum()

    print(
        f"{label:16} "
        f"Train={train_count:6} "
        f"Val={val_count:6} "
        f"Test={test_count:6}"
    )

print("\nSAVED:")
print("dataset/train.csv")
print("dataset/validation.csv")
print("dataset/test.csv")
