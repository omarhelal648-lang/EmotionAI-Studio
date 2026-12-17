import os
import urllib.request

os.makedirs("audio", exist_ok=True)

url = "https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/1.flac"
audio_path = "audio/test.flac"

print("Downloading sample audio...")
urllib.request.urlretrieve(url, audio_path)
print("DOWNLOAD COMPLETED!")

from speech_recognition import SpeechRecognizer

print("\nLoading Whisper...")
recognizer = SpeechRecognizer(model_size="small")

print("\nTranscribing audio...")
result = recognizer.transcribe(audio_path, language="en")

print("\n========== TRANSCRIPTION ==========")
print(result["text"])
print("Language:", result["language"])
print("Confidence:", result["language_probability"])
print("===================================")

