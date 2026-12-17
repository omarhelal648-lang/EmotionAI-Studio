import json
import tempfile
from pathlib import Path

import torch
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from src.speech_recognition import SpeechRecognizer

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "results" / "best_model"
UPLOAD_DIR = BASE_DIR / "audio" / "uploads"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MAX_FILE_SIZE = 25 * 1024 * 1024
ALLOWED_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}

app = FastAPI(title="Emotion AI API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Loading Emotion AI model...")

with open(MODEL_PATH / "labels.json", "r", encoding="utf-8") as f:
    labels = json.load(f)

tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_PATH))

model.to(device)
model.eval()

print("EMOTION MODEL LOADED!")
print("Device:", device)
print("Labels:", len(labels))

# Whisper loads only when the first audio file is uploaded.
speech_recognizer = None


class TextRequest(BaseModel):
    text: str


def get_speech_recognizer():
    global speech_recognizer

    if speech_recognizer is None:
        print("Loading Whisper for the first time...")
        speech_recognizer = SpeechRecognizer(model_size="small")

    return speech_recognizer


def predict_emotions(text):
    if not text.strip():
        raise ValueError("No text was provided for emotion analysis.")

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.sigmoid(outputs.logits)[0]

    results = [
        {
            "emotion": labels[i],
            "score": round(probabilities[i].item() * 100, 2)
        }
        for i in range(len(labels))
    ]

    results.sort(key=lambda x: x["score"], reverse=True)

    return results


@app.get("/")
def home():
    return {
        "message": "Emotion AI API is running",
        "model": "DistilBERT",
        "labels": len(labels),
        "device": str(device)
    }


@app.get("/health")
def health():
    return {
        "status": "ready",
        "device": str(device)
    }


@app.post("/predict")
def predict(request: TextRequest):
    if not request.text.strip():
        return {"error": "Please enter some text"}

    results = predict_emotions(request.text)

    return {
        "text": request.text,
        "predictions": results,
        "device": str(device)
    }


@app.post("/analyze-audio")
async def analyze_audio(file: UploadFile = File(...)):
    extension = Path(file.filename or "").suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported audio format. Use WAV, MP3, FLAC, M4A or OGG."
        )

    audio_path = None

    try:
        audio_data = await file.read()

        if not audio_data:
            raise HTTPException(
                status_code=400,
                detail="The uploaded audio file is empty."
            )

        if len(audio_data) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Audio file is too large. Maximum size is 25 MB."
            )

        with tempfile.NamedTemporaryFile(
            suffix=extension,
            dir=UPLOAD_DIR,
            delete=False
        ) as temp_file:
            temp_file.write(audio_data)
            audio_path = Path(temp_file.name)

        recognizer = get_speech_recognizer()

        transcription = recognizer.transcribe(
            str(audio_path),
            language=None
        )

        transcript_text = transcription["text"].strip()

        if not transcript_text:
            raise HTTPException(
                status_code=422,
                detail="No speech could be detected in this audio."
            )

        predictions = predict_emotions(transcript_text)

        return {
            "filename": file.filename,
            "transcription": transcript_text,
            "language": transcription["language"],
            "language_probability": transcription["language_probability"],
            "predictions": predictions,
            "device": str(device)
        }

    except HTTPException:
        raise

    except Exception as e:
        print("AUDIO ANALYSIS ERROR:", repr(e))
        raise HTTPException(
            status_code=500,
            detail=f"Audio analysis failed: {str(e)}"
        )

    finally:
        if audio_path and audio_path.exists():
            audio_path.unlink()

        await file.close()
