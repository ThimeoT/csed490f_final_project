"""S0 MT: Hugging Face NLLB-200, PyTorch FP32 eager, beam search."""
from __future__ import annotations

from translator.stages.base import MT, NLLB_CODES


class HFNLLBMT(MT):
    def __init__(self, cfg: dict, num_threads: int = 4):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        torch.set_num_threads(num_threads)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(cfg["model"])
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            cfg["model"], torch_dtype=torch.float32).eval()
        self.beam = cfg.get("beam_size", 5)

    def translate(self, text: str, src: str, tgt: str) -> str:
        if not text:
            return ""
        self.tok.src_lang = NLLB_CODES[src]
        inputs = self.tok(text, return_tensors="pt")
        with self.torch.inference_mode():
            out = self.model.generate(
                **inputs, num_beams=self.beam, max_new_tokens=256,
                forced_bos_token_id=self.tok.convert_tokens_to_ids(NLLB_CODES[tgt]))
        self.last_n_tokens = int(out.shape[1])
        return self.tok.decode(out[0], skip_special_tokens=True).strip()
