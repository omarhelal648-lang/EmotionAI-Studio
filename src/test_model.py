import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "distilbert-base-uncased"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Loading DistilBERT...")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=36,
    problem_type="multi_label_classification"
)

print("\nMODEL READY!")
print("Tokenizer:", MODEL_NAME)
print("Number of labels:", model.config.num_labels)
print("Device:", "CUDA" if torch.cuda.is_available() else "CPU")

test = tokenizer(
    "I am very happy today!",
    return_tensors="pt"
)

print("Tokenization test:", test["input_ids"].shape)
