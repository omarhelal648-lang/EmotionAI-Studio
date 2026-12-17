
AI-Powered Emotion Detection from Text and Audio

EmotionAI Studio is an AI-powered emotion analysis application that detects human emotions from written text and audio files.

The project combines a fine-tuned DistilBERT model for multi-class emotion classification with Faster-Whisper for speech-to-text transcription, providing an interactive dashboard built with React.
- 36 Emotion Categories: Classifies text into 36 different emotion categories.
- Text Emotion Analysis: Analyzes written text and identifies the most likely emotions.
- Audio Emotion Analysis: Upload audio files and automatically transcribe speech.
- Speech Recognition: Uses Faster-Whisper to support English and Arabic transcription.
- Interactive Dashboard: Displays emotion scores, charts, and classification results.
- REST API: FastAPI backend for model inference.
- Responsive Interface: React-based frontend.
Note: Audio emotion analysis is based on the transcribed words, not vocal tone or acoustic emotion recognition.
A fine-tuned DistilBERT model used for 36-class emotion classification.
Used to convert uploaded audio into text before sending the transcription to the emotion classification model.
ComponentTechnology
AI ModelDistilBERT
Speech RecognitionFaster-Whisper
BackendPython, FastAPI
FrontendReact, Vite
VisualizationRecharts
API ServerUvicorn
```
EmotionAI-Studio/
│
├── app.py
├── src/
│   ├── train.py
│   ├── predict.py
│   ├── speech_recognition.py
│   └── ...
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── App.css
│   │   └── index.css
│   ├── package.json
│   └── ...
│
├── .gitignore
└── README.md
```
```
git clone https://github.com/omarhelal648-lang/EmotionAI-Studio.git
cd EmotionAI-Studio
```
```
python -m venv venv
```
Windows PowerShell:
```
.\venv\Scripts\Activate.ps1
```
```
pip install torch transformers datasets pandas scikit-learn accelerate safetensors fastapi uvicorn python-multipart faster-whisper
```
The trained model files are not included in this repository.

Place your trained model files in:
```
results/best_model/
```
This directory should contain the model configuration, weights, tokenizer files, and labels.json.
To store downloaded AI models on another drive:
```
$env:HF_HOME = "D:\AI-Models\huggingface"
$env:HF_HUB_CACHE = "D:\AI-Models\huggingface\hub"
```
From the project root:
```
python -m uvicorn app:app --host 127.0.0.1 --port 8001
```
API documentation:

http://127.0.0.1:8001/docs
Open another terminal:
```
cd frontend
npm install
npm run dev
```
Open the application:

http://localhost:5173
- WAV
- MP3
- FLAC
- M4A
- OGG
Maximum upload size: 25 MB.
MethodEndpointDescription
GET/API information
GET/healthHealth check
POST/predictAnalyze text emotions
POST/analyze-audioTranscribe and analyze audio
The classifier supports 36 emotion labels, including:

Joy, Happiness, Love, Excitement, Gratitude, Optimism, Pride, Relief, Admiration, Amusement, Approval, Caring, Desire, Curiosity, Surprise, Confusion, Realization, Disapproval, Disappointment, Frustration, Anxiety, Fear, Sadness, Loneliness, Grief, Anger, Annoyance, Disgust, Shame, Guilt, Embarrassment, Regret, Jealousy, Envy, Nervousness, and Neutral.
- Improve model accuracy and evaluation.
- Add more language support.
- Add real-time audio analysis.
- Improve dashboard analytics.
- Explore vocal-tone emotion recognition.
Omar Helal

GitHub: https://github.com/omarhelal648-lang

Project: [EmotionAI Studio](https://github.com/omarhelal648-lang/EmotionAI-Studio)
Built with Python, React, and Artificial Intelligence.

