"""S1 MT: NLLB-200 converted to CTranslate2 (INT8 on the Pi, FP16 on the RTX 4090).
Conversion: scripts/setup_models.py (runs ct2-transformers-converter)."""
from __future__ import annotations

from translator.stages.base import MT, NLLB_CODES, NO_REPEAT_NGRAM, mt_max_tokens


class CT2NLLBMT(MT):
    def __init__(self, cfg: dict, num_threads: int = 4):
        import ctranslate2
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(cfg["tokenizer"])
        self.tr = ctranslate2.Translator(cfg["model"], device=cfg.get("device", "cpu"),
                                         compute_type=cfg.get("compute_type", "int8"),
                                         intra_threads=num_threads)
        self.beam = cfg.get("beam_size", 1)

    def translate(self, text: str, src: str, tgt: str) -> str:
        if not text:
            return ""
        self.tok.src_lang = NLLB_CODES[src]
        tokens = self.tok.convert_ids_to_tokens(self.tok.encode(text))
        res = self.tr.translate_batch([tokens], target_prefix=[[NLLB_CODES[tgt]]], beam_size=self.beam,
                                      max_decoding_length=mt_max_tokens(len(tokens)) + 1,  # + language token
                                      no_repeat_ngram_size=NO_REPEAT_NGRAM)
        out = res[0].hypotheses[0][1:]  # drop the target-language token
        self.last_n_tokens = len(out)
        return self.tok.decode(self.tok.convert_tokens_to_ids(out), skip_special_tokens=True).strip()
