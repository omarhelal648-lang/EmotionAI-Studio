import sounddevice as sd
from scipy.io.wavfile import write

SAMPLE_RATE = 48000
DURATION = 10
OUTPUT_FILE = "audio/test.wav"
DEVICE = 1

print("Microphone:", sd.query_devices(DEVICE)["name"])
print("Recording... Speak now for 10 seconds!")

try:
    with sd.InputStream(
        device=DEVICE,
        samplerate=SAMPLE_RATE,
        channels=2,
        dtype="int16"
    ) as stream:

        recording, overflowed = stream.read(SAMPLE_RATE * DURATION)

    write(OUTPUT_FILE, SAMPLE_RATE, recording)

    print("RECORDING COMPLETED!")
    print("Saved:", OUTPUT_FILE)

    if overflowed:
        print("Warning: Audio overflow detected.")

except Exception as e:
    print("RECORDING ERROR:", repr(e))
