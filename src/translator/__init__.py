"""Real-time hybrid edge/cloud EN<->KO speech translator (CSED490F, Team 5)."""

# Load torch (when installed) BEFORE CTranslate2 / ONNX Runtime. On the Pi (aarch64), CTranslate2 brings its
# own older OpenBLAS: if it is loaded first, torch binds to it and fails with "undefined symbol: sbgemm_".
# transformers imports torch anyway as soon as it is installed, so this costs nothing extra.
try:
    import torch  # noqa: F401
except ImportError:
    pass

SAMPLE_RATE = 16_000  # all audio inside the pipeline: 16 kHz mono float32 in [-1, 1]
