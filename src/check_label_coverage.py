import pandas as pd

df = pd.read_csv("dataset/goemotions_deduplicated.csv")

target_labels = {
    "joy", "happiness", "love", "excitement", "gratitude",
    "optimism", "pride", "relief", "admiration", "amusement",
    "approval", "caring", "desire", "curiosity", "surprise",
    "confusion", "realization", "disapproval", "disappointment",
    "frustration", "anxiety", "fear", "sadness", "loneliness",
    "grief", "anger", "annoyance", "disgust", "shame", "guilt",
    "embarrassment", "regret", "jealousy", "envy", "nervousness",
    "neutral"
}

available_labels = set()

for value in df["labels"].dropna():
    available_labels.update(value.split("|"))

missing = sorted(target_labels - available_labels)
extra = sorted(available_labels - target_labels)

print("TARGET LABELS:", len(target_labels))
print("AVAILABLE LABELS:", len(available_labels))

print("\nAVAILABLE LABELS:")
for label in sorted(available_labels):
    print("-", label)

print("\nMISSING TARGET LABELS:")
for label in missing:
    print("-", label)

print("\nEXTRA SOURCE LABELS:")
for label in extra:
    print("-", label)

print("\nLABEL COVERAGE CHECK COMPLETED!")
