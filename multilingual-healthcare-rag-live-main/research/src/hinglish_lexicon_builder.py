"""
Hinglish-to-English Parallel Lexicon Builder & Translator
=========================================================
Extracts high-confidence Hinglish->English token alignments from the
13,738-pair hinglish_english_parallel_corpus.csv using smoothed PMI,
and combines them with medical concept bridging for Hinglish claim normalization.
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
UP_V3 = ROOT / "research" / "data" / "uploaded_v3"
OUT_RES = ROOT / "research_outputs" / "results"
OUT_RES.mkdir(parents=True, exist_ok=True)


def tokenize_alpha(text: str):
    return re.findall(r"[a-z]{2,}", str(text).lower())


def build_lexicon(min_count: int = 12) -> dict:
    df = pd.read_csv(UP_V3 / "hinglish_english_parallel_corpus.csv", dtype=str, keep_default_na=False)
    src_cnt = Counter()
    tgt_cnt = Counter()
    cooc = defaultdict(Counter)

    for row in df.itertuples(index=False):
        s_toks = set(tokenize_alpha(row.Sentence))
        t_toks = set(tokenize_alpha(row.English_Translation))
        # Only align Hinglish tokens that are NOT identical to an English token in the same sentence
        hing_only = s_toks - t_toks
        eng_only = t_toks - s_toks
        for w in hing_only:
            src_cnt[w] += 1
            for e in eng_only:
                cooc[w][e] += 1
        for e in t_toks:
            tgt_cnt[e] += 1

    n_docs = len(df)
    lexicon = {}
    for w, cnt in src_cnt.items():
        if cnt < min_count:
            continue
        best_e, best_score = None, 0.0
        for e, c_we in cooc[w].items():
            if c_we < 5:
                continue
            # Smoothed conditional probability * PMI
            p_e_given_w = c_we / cnt
            pmi = (c_we * n_docs) / (cnt * max(tgt_cnt[e], 1))
            score = p_e_given_w * min(pmi, 15.0)
            if score > best_score:
                best_score = score
                best_e = e
        if best_e and best_score >= 0.45:
            lexicon[w] = best_e

    # Merge curated medical & grammar Hinglish essentials (never overwrite medical meanings)
    medical_core = {
        "kya": "", "hai": "is", "hain": "are", "hota": "causes", "hoti": "causes",
        "karta": "does", "karti": "does", "karte": "do", "nahi": "not", "nahin": "not",
        "se": "from", "me": "in", "mein": "in", "ko": "to", "ke": "of", "ki": "of", "ka": "of",
        "theek": "cure", "thik": "cure", "ilaj": "treatment", "ilaaj": "treatment",
        "bimari": "disease", "bimaari": "disease", "dawa": "medicine", "dawai": "medicine",
        "haldi": "turmeric", "doodh": "milk", "bukhar": "fever", "khansi": "cough",
        "sardi": "common cold", "jukam": "common cold", "dard": "pain", "sir": "head",
        "pet": "stomach", "khana": "eating", "khane": "eating", "peene": "drinking",
        "pine": "drinking", "kam": "reduces", "badhta": "increases", "badhati": "increases",
        "bachata": "prevents", "bachati": "prevents", "rokta": "prevents", "rokti": "prevents",
        "surakshit": "safe", "zaroori": "necessary", "jaruri": "necessary", "madhumeh": "diabetes",
        "sugar": "sugar", "garam": "hot", "pani": "water", "paani": "water", "pahenne": "wearing",
        "pehnne": "wearing", "lagane": "taking", "lagwane": "getting",
    }
    lexicon.update(medical_core)
    out_path = OUT_RES / "hinglish_english_lexicon.json"
    out_path.write_text(json.dumps(lexicon, indent=2), encoding="utf-8")
    print(f"Built Hinglish->English lexicon with {len(lexicon)} entries -> {out_path}")
    return lexicon


if __name__ == "__main__":
    build_lexicon()
