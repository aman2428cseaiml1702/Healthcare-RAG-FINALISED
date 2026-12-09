"""
Multilingual Corpus Expansion (3,000 Hindi + 3,000 Natural Hinglish)
====================================================================
1. Selects up to 3,000 balanced verified English claims (1,000 Supported, 1,000 Refuted,
   1,000 Uncertain) from HealthVer-Train + verified_evidence_corpus, strictly disjoint
   from Validation (N=151), Exploratory Test (N=149), Independent Test (N=210),
   HealthVer Dev, and HealthVer Test.
2. Translates to Hindi (Devanagari) via batched cached MT (en_hi_translation_cache.json)
   and generates natural Romanized Hinglish preserving medical terms & qualifiers.
3. Flags all machine-translated records (machine_translated=True, needs_human_review=True)
   and preserves claim_group_id so originals & translations remain in train_corpus.
"""

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PROC = ROOT / "research" / "data" / "processed"
DATA_EVAL = ROOT / "research" / "data" / "evaluation"
UP_HV = ROOT / "research" / "data" / "uploaded_v3" / "HealthVer" / "data"
OUT_LOGS = ROOT / "research_outputs" / "logs"
OUT_LOGS.mkdir(parents=True, exist_ok=True)
CACHE_PATH = OUT_LOGS / "en_hi_translation_cache.json"

# Devanagari to Romanized Hinglish phonetic table
CONS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
    "ष": "sh", "स": "s", "ह": "h", "क़": "q", "ख़": "kh",
    "ग़": "gh", "ज़": "z", "ड़": "d", "ढ़": "dh", "फ़": "f",
}
INDEP_VOW = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
}
MATRAS = {
    "ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo",
    "ृ": "ri", "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "्": "",
}
NASAL = {"ं": "n", "ँ": "n", "ः": "h"}

HINGLISH_WORD_FIXES = {
    "haai": "hai", "hain": "hain", "nhi": "nahi", "naheen": "nahi",
    "hotee": "hoti", "hotaa": "hota", "kartaa": "karta", "kartee": "karti",
    "karte": "karte", "saktaa": "sakta", "sakte": "sakte", "saktee": "sakti",
    "ke": "ke", "kee": "ki", "kaa": "ka", "men": "mein", "se": "se", "ko": "ko",
    "kyaa": "kya", "rog": "disease", "bimaaree": "bimari", "davaa": "dawa",
    "upachaar": "treatment", "teekaa": "vaccine", "teeke": "vaccines",
}


def devanagari_to_hinglish(hi_text: str) -> str:
    out = []
    words = str(hi_text).split()
    for w in words:
        if not re.search(r"[\u0900-\u097F]", w):
            out.append(w)
            continue
        res = []
        i = 0
        chars = list(w)
        n = len(chars)
        while i < n:
            ch = chars[i]
            if ch in CONS:
                res.append(CONS[ch])
                nxt = chars[i + 1] if i + 1 < n else ""
                if nxt in MATRAS:
                    res.append(MATRAS[nxt])
                    i += 2
                    continue
                elif nxt in NASAL:
                    res.append("a" + NASAL[nxt])
                    i += 2
                    continue
                elif i < n - 1 and nxt in CONS:
                    res.append("a")
            elif ch in INDEP_VOW:
                res.append(INDEP_VOW[ch])
            elif ch in NASAL:
                res.append(NASAL[ch])
            elif ch == "।":
                res.append(".")
            elif re.match(r"[A-Za-z0-9.,?!%/-]", ch):
                res.append(ch)
            i += 1
        rom = "".join(res)
        rom_low = rom.lower()
        out.append(HINGLISH_WORD_FIXES.get(rom_low, rom))
    return re.sub(r"\s+", " ", " ".join(out)).strip()


def translate_single(text: str) -> str:
    u = "https://translate.googleapis.com/translate_a/single?client=gtx&sl=en&tl=hi&dt=t&q=" + urllib.parse.quote(text)
    res = json.loads(urllib.request.urlopen(u, timeout=10).read().decode("utf-8"))
    return "".join(seg[0] for seg in res[0]).strip()


def translate_batch(texts: List[str], cache: Dict[str, str]) -> List[str]:
    missing = [t for t in texts if t not in cache]
    if missing:
        for i in range(0, len(missing), 10):
            chunk = missing[i : i + 10]
            joined = "\n".join(c.replace("\n", " ").strip() for c in chunk)
            try:
                u = "https://translate.googleapis.com/translate_a/single?client=gtx&sl=en&tl=hi&dt=t&q=" + urllib.parse.quote(joined)
                res = json.loads(urllib.request.urlopen(u, timeout=12).read().decode("utf-8"))
                hi_joined = "".join(seg[0] for seg in res[0]).strip()
                lines = [ln.strip() for ln in hi_joined.split("\n") if ln.strip()]
                if len(lines) == len(chunk):
                    for src, dst in zip(chunk, lines):
                        cache[src] = dst
                else:
                    for src in chunk:
                        cache[src] = translate_single(src)
                        time.sleep(0.05)
            except Exception:
                for src in chunk:
                    try:
                        cache[src] = translate_single(src)
                    except Exception:
                        cache[src] = ""
                    time.sleep(0.05)
            if (i // 10) % 10 == 0:
                CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"  Translated {min(i+10, len(missing))}/{len(missing)} claims...", flush=True)
            time.sleep(0.05)
        CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    return [cache.get(t, "") for t in texts]


def main():
    ev_df = pd.read_csv(DATA_PROC / "verified_evidence_corpus.csv", dtype=str, keep_default_na=False)
    s300 = pd.read_csv(DATA_EVAL / "standardized_evaluation_300.csv", dtype=str, keep_default_na=False)
    ind210 = pd.read_csv(DATA_EVAL / "independent_benchmark_210.csv", dtype=str, keep_default_na=False)
    hv_tr = pd.read_csv(UP_HV / "healthver_train.csv", dtype=str, keep_default_na=False)
    hv_dv = pd.read_csv(UP_HV / "healthver_dev.csv", dtype=str, keep_default_na=False)
    hv_ts = pd.read_csv(UP_HV / "healthver_test.csv", dtype=str, keep_default_na=False)

    blocked_claims = (
        set(s300["claim_text"].str.lower().str.strip())
        | set(ind210["claim_text"].str.lower().str.strip())
        | set(hv_dv["claim"].str.lower().str.strip())
        | set(hv_ts["claim"].str.lower().str.strip())
    )

    # Assemble eligible verified English pool (HealthVer-Train + verified_evidence_corpus EN)
    pool = []
    seen = set()
    lbl_hv = {"Supports": "Supported", "Refutes": "Refuted", "Neutral": "Uncertain"}
    for row in hv_tr.itertuples(index=False):
        cl = str(row.claim).strip()
        ev = str(row.evidence).strip()
        cl_low = cl.lower()
        if not cl or not ev or len(ev) < 25 or cl_low in blocked_claims or cl_low in seen:
            continue
        seen.add(cl_low)
        pool.append({
            "orig_id": f"HV_TR_{row.id}", "claim_en": cl, "evidence_text": ev,
            "label": lbl_hv[row.label], "source": "HealthVer-Train", "url": "",
            "group_id": f"GRP_HV_{row.id}",
        })

    lbl_ev = {"supports": "Supported", "refutes": "Refuted", "uncertain": "Uncertain"}
    for row in ev_df[ev_df["language"] == "en"].itertuples(index=False):
        cl = str(row.claim_topic).strip()
        ev = str(row.evidence_text).strip()
        cl_low = cl.lower()
        if not cl or not ev or len(ev) < 25 or cl_low in blocked_claims or cl_low in seen or row.stance not in lbl_ev:
            continue
        seen.add(cl_low)
        pool.append({
            "orig_id": f"EV_{row.id}", "claim_en": cl, "evidence_text": ev,
            "label": lbl_ev[row.stance], "source": row.dataset_source_clean, "url": row.url,
            "group_id": f"GRP_EV_{row.id}",
        })

    pool_df = pd.DataFrame(pool)
    print("Eligible English pool by class:", pool_df["label"].value_counts().to_dict(), flush=True)

    # Sample up to 1,000 per class = 3,000 balanced English source claims
    sampled = pool_df.groupby("label", group_keys=False).apply(
        lambda g: g.sample(min(1000, len(g)), random_state=42)
    ).reset_index(drop=True)
    print(f"Sampled {len(sampled)} balanced English source claims.", flush=True)

    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8")) if CACHE_PATH.exists() else {}
    hi_claims = translate_batch(sampled["claim_en"].tolist(), cache)

    new_records = []
    for row, hi_txt in zip(sampled.itertuples(index=False), hi_claims):
        if not hi_txt:
            continue
        hing_txt = devanagari_to_hinglish(hi_txt)
        for lang_tag, c_txt, method in [
            ("hi", hi_txt, "google_gtx_en_hi"),
            ("hinglish", hing_txt, "google_gtx_en_hi+romanized_hinglish"),
        ]:
            new_records.append({
                "id": f"MT_{lang_tag.upper()}_{row.orig_id}",
                "claim_topic": c_txt,
                "original_claim_en": row.claim_en,
                "claim_group_id": row.group_id,
                "evidence_text": row.evidence_text,
                "stance": {"Supported": "supports", "Refuted": "refutes", "Uncertain": "uncertain"}[row.label],
                "source": f"{row.source} (MT-{lang_tag.upper()})",
                "source_tier": "Tier 1 - Verified English Evidence (MT Claim)",
                "author_credentials": "Original English Evidence Preserved",
                "url": row.url,
                "authors": row.source,
                "clinical_explanation": row.evidence_text,
                "full_abstract": row.evidence_text,
                "article_title": c_txt[:120],
                "date": "",
                "language": lang_tag,
                "dataset_source_clean": f"{row.source}_MT",
                "split": "train_corpus",
                "machine_translated": "True",
                "needs_human_review": "True",
                "translation_method": method,
            })

    df_mt = pd.DataFrame(new_records)
    out_mt = DATA_PROC / "multilingual_translated_6000.csv"
    df_mt.to_csv(out_mt, index=False)
    print(f"Saved {len(df_mt)} translated records -> {out_mt}")
    print(df_mt.groupby(["language", "stance"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
