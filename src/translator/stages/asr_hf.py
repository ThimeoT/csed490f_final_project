"""S0 ASR: Hugging Face Whisper, PyTorch FP32 eager, beam search. Encoder and decoder timed separately."""
from __future__ import annotations

import re
import time

import numpy as np

from translator.stages.base import ASR, ASRResult, NO_REPEAT_NGRAM, asr_max_tokens

_LANG_TOKEN = re.compile(r"<\|(en|ko)\|>")


class HFWhisperASR(ASR):
    def __init__(self, cfg: dict, num_threads: int = 4):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        torch.set_num_threads(num_threads)
        self.torch = torch
        self.proc = WhisperProcessor.from_pretrained(cfg["model"])
        self.model = WhisperForConditionalGeneration.from_pretrained(
            cfg["model"], torch_dtype=torch.float32).eval()
        self.beam = cfg.get("beam_size", 5)

    def transcribe(self, audio: np.ndarray, lang: str | None = None) -> ASRResult:
        torch = self.torch
        feats = self.proc(audio, sampling_rate=16_000, return_tensors="pt").input_features
        with torch.inference_mode():
            t0 = time.perf_counter()
            enc = self.model.model.encoder(feats)
            t1 = time.perf_counter()
            out = self.model.generate(
                encoder_outputs=enc, num_beams=self.beam, language=lang, task="transcribe",
                max_new_tokens=asr_max_tokens(len(audio) / 16_000), no_repeat_ngram_size=NO_REPEAT_NGRAM,
                return_dict_in_generate=True, output_scores=True)
            t2 = time.perf_counter()
        seq = out.sequences[0]
        raw = self.proc.decode(seq, skip_special_tokens=False)
        m = _LANG_TOKEN.search(raw)
        detected = lang or (m.group(1) if m else "en")
        text = self.proc.decode(seq, skip_special_tokens=True).strip()
        # generated text tokens only (no <|startoftranscript|>, language, task, <|endoftext|>), as in S1
        special = set(self.proc.tokenizer.all_special_ids)
        n_tok = sum(1 for t in seq.tolist() if t not in special)
        avg_lp = None
        if getattr(out, "sequences_scores", None) is not None:   # beam search: length-normalised log-prob
            avg_lp = float(out.sequences_scores[0])
        return ASRResult(text, detected, avg_lp, encoder_s=t1 - t0, decoder_s=t2 - t1, n_tokens=n_tok)
