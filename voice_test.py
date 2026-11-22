
"""
Push-to-talk speech recognition test for the IT Support Assistant.

Records 10 seconds from the microphone and transcribes speech
using Faster-Whisper's multilingual base model.
"""

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

MICROPHONE_DEVICE = 1
SAMPLE_RATE = 16000
RECORD_SECONDS = 10
MODEL_SIZE = "base"


def main():
    print("\n===== VOICE RECOGNITION TEST =====", flush=True)
    print("Loading Faster-Whisper multilingual model...", flush=True)

    model = WhisperModel(
        MODEL_SIZE,
        device="cpu",
        compute_type="int8",
    )

    print(
        f"Recording from microphone device {MICROPHONE_DEVICE} "
        f"for {RECORD_SECONDS} seconds...",
        flush=True,
    )

    audio = sd.rec(
        int(RECORD_SECONDS * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        device=MICROPHONE_DEVICE,
    )

    sd.wait()

    audio = np.asarray(audio, dtype=np.float32).reshape(-1)

    audio_level = float(np.max(np.abs(audio))) if audio.size else 0.0

    print(f"Recording complete. Audio level: {audio_level:.4f}", flush=True)

    if audio_level < 0.005:
        print(
            "Very little sound was detected. Check the microphone.",
            flush=True,
        )
        return

    print("Detecting spoken language...", flush=True)

    # First pass: automatically detect the language
    detected_segments, info = model.transcribe(
        audio,
        beam_size=5,
        vad_filter=True,
        language=None,
    )

    # Complete the first pass
    list(detected_segments)

    detected_language = info.language

    print(
        f"Detected language: {detected_language} "
        f"(confidence: {info.language_probability:.2f})",
        flush=True,
    )

    # Language-specific prompts
    language_prompts = {
        "hi": "हिंदी भाषा में देवनागरी लिपि में सही शब्द लिखें।",
        "mr": "मराठी भाषेत देवनागरी लिपीत योग्य शब्द लिहा।",
    }

    # Second pass: transcribe using detected language
    transcription_options = {
        "beam_size": 5,
        "vad_filter": True,
        "language": detected_language,
    }

    if detected_language in language_prompts:
        transcription_options["initial_prompt"] = (
            language_prompts[detected_language]
        )

    segments, _ = model.transcribe(
        audio,
        **transcription_options,
    )

    transcript = " ".join(
        segment.text.strip() for segment in segments
    ).strip()

    print("\n===== RECOGNIZED TEXT =====")
    print(transcript if transcript else "No speech was recognized.")

    print("\n===== TEST FINISHED =====")


if __name__ == "__main__":
    main()
