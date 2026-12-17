import torch
from faster_whisper import WhisperModel

class SpeechRecognizer:

    def __init__(self, model_size="small"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.compute_type = "float16" if self.device == "cuda" else "int8"

        print("Loading Whisper model...")
        print("Device:", self.device)

        self.model = WhisperModel(
            model_size,
            device=self.device,
            compute_type=self.compute_type
        )

        print("WHISPER MODEL READY!")

    def transcribe(self, audio_path, language=None):
        segments, info = self.model.transcribe(
            audio_path,
            language=language,
            beam_size=5,
            vad_filter=True
        )

        text = " ".join(segment.text.strip() for segment in segments)

        return {
            "text": text,
            "language": info.language,
            "language_probability": round(info.language_probability, 3)
        }


if __name__ == "__main__":
    recognizer = SpeechRecognizer()
    print("Whisper is ready!")
    print("Supported: Arabic and English")
