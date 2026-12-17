import torch
import json
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = "results/best_model"

print("Loading model...")

with open(f"{MODEL_PATH}/labels.json", "r", encoding="utf-8") as f:
    labels = json.load(f)

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

print("MODEL LOADED SUCCESSFULLY!")
print("Device:", device)
print("Number of labels:", len(labels))

def predict(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.sigmoid(outputs.logits)[0]

    results = [
        (labels[i], probabilities[i].item())
        for i in range(len(labels))
    ]

    results.sort(key=lambda x: x[1], reverse=True)

    print("\nText:", text)
    print("Predicted emotions:")

    selected = [(label, score) for label, score in results if score >= 0.5]

    if not selected:
        selected = results[:3]

    for label, score in selected:
        print(f"{label}: {score * 100:.2f}%")

while True:
    text = input("\nEnter English text (or exit): ")

    if text.lower() == "exit":
        break

    if text.strip():
        predict(text)
