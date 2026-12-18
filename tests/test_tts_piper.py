"""Smoke test of Piper EN + KO (skipped until `python scripts/setup_models.py piper` has been run)."""
from pathlib import Path

import pytest

VOICES = Path(__file__).resolve().parents[1] / "models" / "piper"
CFG = {"voices": {"en": str(VOICES / "en_US-lessac-medium.onnx"),
                  "ko": str(VOICES / "ko_KR-kss-medium.onnx")}}


@pytest.mark.skipif(not all(Path(p).exists() for p in CFG["voices"].values()), reason="voices not downloaded")
@pytest.mark.parametrize("lang,text", [("en", "Where is the station?"), ("ko", "역이 어디에 있나요?")])
def test_piper_synthesizes(lang, text):
    from translator.stages.tts_piper import PiperTTS

    chunks = list(PiperTTS(CFG).synthesize(text, lang))
    assert chunks and chunks[0].sample_rate > 0
    seconds = sum(len(c.pcm16) for c in chunks) / 2 / chunks[0].sample_rate
    assert 0.5 < seconds < 10
