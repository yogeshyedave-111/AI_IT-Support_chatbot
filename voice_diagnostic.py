"""
Temporary Faster-Whisper compatibility diagnostic.
Save this file in the project root, beside voice_test.py.
This does not modify any existing project files.
"""

import sys

print("===== FASTER-WHISPER DIAGNOSTIC =====", flush=True)
print("Python:", sys.version, flush=True)

try:
    import ctranslate2
    print("CTranslate2 version:", ctranslate2.__version__, flush=True)
    print("CPU compute types:", ctranslate2.get_supported_compute_types("cpu"), flush=True)
except Exception as exc:
    print("CTranslate2 check failed:", repr(exc), flush=True)
    raise

try:
    from faster_whisper import WhisperModel
    print("Faster-Whisper imported successfully.", flush=True)
except Exception as exc:
    print("Faster-Whisper import failed:", repr(exc), flush=True)
    raise

print("Trying to load the base model using CPU float32...", flush=True)
model = WhisperModel(
    "base",
    device="cpu",
    compute_type="float32",
)
print("SUCCESS: Faster-Whisper model loaded using CPU float32.", flush=True)
print("===== DIAGNOSTIC FINISHED =====", flush=True)
    