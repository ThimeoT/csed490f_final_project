"""Download / convert the models used by the local tier into models/.

    python scripts/setup_models.py piper silero        # on the Pi or the laptop
    python scripts/setup_models.py nllb-ct2            # on the laptop (needs torch: pip install -e .[convert]),
                                                       # then copy models/ct2 to the Pi
Whisper models for S0/S1 are downloaded automatically by transformers / faster-whisper on first use.
The Hailo HEF (S2) comes from Hailo's Whisper example (see src/translator/stages/asr_hailo.py).
"""
from __future__ import annotations

import subprocess
import sys
import urllib.request
from pathlib import Path

MODELS = Path(__file__).resolve().parents[1] / "models"
SILERO_URL = "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
PIPER_VOICES = ["en_US-lessac-medium", "ko_KR-kss-medium"]
NLLB = "facebook/nllb-200-distilled-600M"


def piper() -> None:
    out = MODELS / "piper"
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "piper.download_voices", "--data-dir", str(out), *PIPER_VOICES],
                   check=True)


def silero() -> None:
    out = MODELS / "silero" / "silero_vad.onnx"
    out.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(SILERO_URL, out)
    print("saved", out)


def nllb_ct2() -> None:
    out = MODELS / "ct2" / "nllb-200-distilled-600M-int8"
    subprocess.run(["ct2-transformers-converter", "--model", NLLB, "--output_dir", str(out),
                    "--quantization", "int8", "--force"], check=True)


TASKS = {"piper": piper, "silero": silero, "nllb-ct2": nllb_ct2}

if __name__ == "__main__":
    for name in sys.argv[1:] or ["piper", "silero"]:
        TASKS[name]()
