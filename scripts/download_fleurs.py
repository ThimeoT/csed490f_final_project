"""Build the evaluation set: N parallel FLEURS test sentences in English AND Korean.

FLEURS sentences share the same `id` across languages, so the Korean transcription of
sentence i is the reference translation of the English audio of sentence i (and vice versa).

    python scripts/download_fleurs.py --n 50
Output: data/fleurs/{en,ko}/<id>.wav + data/fleurs/manifest.jsonl
  one line per utterance: {uid, lang, path, transcription, ref_translation, tgt_lang}
Note: downloads the full test audio archive of each language once (a few hundred MB).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import tarfile
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "google/fleurs"
LANGS = {"en": "en_us", "ko": "ko_kr"}
OUT = Path(__file__).resolve().parents[1] / "data" / "fleurs"


def read_tsv(code: str) -> dict[str, dict]:
    """FLEURS tsv columns: id, file_name, raw_transcription, transcription, phonemes, num_samples, gender."""
    path = hf_hub_download(REPO, f"data/{code}/test.tsv", repo_type="dataset")
    rows = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            # raw_transcription (case + punctuation kept): it is the MT reference of the other language,
            # and bench/analyze.py normalises it the same way as the ASR output before WER / CER.
            rows.setdefault(r[0], {"file": r[1], "text": r[2]})   # one recording per sentence id
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50, help="sentences per language")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tables = {lang: read_tsv(code) for lang, code in LANGS.items()}
    common = sorted(set(tables["en"]) & set(tables["ko"]), key=int)
    random.Random(args.seed).shuffle(common)
    ids = common[: args.n]
    print(f"{len(common)} parallel test sentences, keeping {len(ids)}")

    manifest = []
    for lang, code in LANGS.items():
        tgt = "ko" if lang == "en" else "en"
        wanted = {tables[lang][i]["file"]: i for i in ids}
        archive = hf_hub_download(REPO, f"data/{code}/audio/test.tar.gz", repo_type="dataset")
        out_dir = OUT / lang
        out_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive) as tar:
            for m in tar:
                name = Path(m.name).name
                if m.isfile() and name in wanted:
                    sid = wanted[name]
                    dst = out_dir / f"{sid}.wav"
                    dst.write_bytes(tar.extractfile(m).read())
                    manifest.append({"uid": f"{lang}_{sid}", "lang": lang, "path": str(dst.relative_to(OUT)),
                                     "transcription": tables[lang][sid]["text"],
                                     "ref_translation": tables[tgt][sid]["text"], "tgt_lang": tgt})
    with open(OUT / "manifest.jsonl", "w", encoding="utf-8") as f:
        for m in sorted(manifest, key=lambda m: m["uid"]):
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(f"wrote {len(manifest)} utterances to {OUT / 'manifest.jsonl'}")


if __name__ == "__main__":
    main()
