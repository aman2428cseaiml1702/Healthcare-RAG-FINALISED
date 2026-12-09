"""
Improved Multilingual Preprocessing & Hinglish/Hindi Normalization Module
=======================================================================
Supports:
1. Unicode NFKC normalization and Devanagari preservation (\u0900-\u097F).
2. Preservation of negation cues, numerical values, and medication dosages.
3. Expanded Romanized Hindi (Hinglish) spelling & phonetic variant normalization.
4. Optional cross-lingual biomedical concept bridging (appending canonical English
   biomedical terms alongside original Hindi/Hinglish text for cross-script retrieval).
"""

import re
import unicodedata
from typing import Dict

# Expanded Hinglish phonetic & spelling normalization (preserves negation & numbers)
HINGLISH_PHONETIC_MAP: Dict[str, str] = {
    r"\b(thik|teek|theek|thk)\b": "theek",
    r"\b(ilaj|ilaaj|elaaj)\b": "ilaj",
    r"\b(dawa|dawai|dawaai|dawayi|davai|davaai)\b": "dawai",
    r"\bh\b": "hai",
    r"\bhn\b": "hain",
    r"\b(kartey|krte|karte)\b": "karte",
    r"\b(karti|krti|karta|krta)\b": "karta",
    r"\b(peeney|peene|pine|pina|peena)\b": "peena",
    r"\b(khaney|khane|khana)\b": "khana",
    r"\b(khatm|khtm|khatam)\b": "khatam",
    r"\b(bimaari|bimari|beemari|bemari)\b": "bimari",
    r"\b(sehat|seht|swasthya)\b": "sehat",
    r"\b(faida|fayda|fayeda|faayda)\b": "fayda",
    r"\b(nuksan|nuksaan|nuqsan)\b": "nuksan",
    r"\b(doodh|dudh|dud)\b": "doodh",
    r"\b(paani|pani)\b": "pani",
    r"\b(bukhar|bukhaar|bhukhar)\b": "bukhar",
    r"\b(khansi|khaansi|khasi)\b": "khansi",
    r"\b(zukam|zukaam|jukam|sardi)\b": "sardi",
    r"\b(teeka|tika|tikakaran)\b": "teeka",
    r"\b(madhumeh|madumeh)\b": "madhumeh",
    r"\b(shakar|shakkar|cheeni|chini)\b": "sugar",
    r"\b(vajan|wajan)\b": "weight",
    r"\b(motapa|motaapa)\b": "obesity",
    r"\b(nahin|nhi|nahi)\b": "nahi",
    r"\b(me|mein|mai)\b": "mein",
    r"\b(garam|garm)\b": "garam",
    r"\b(thand|thanda|thandi)\b": "thanda",
    r"\b(khoon|khun)\b": "khoon",
    r"\b(haddi|haddiyan)\b": "haddi",
    r"\b(aankh|aankhen|ankh)\b": "aankh",
    r"\b(gurda|gurde)\b": "kidney",
    r"\b(jigar)\b": "liver",
    r"\b(phephde|phephda)\b": "lungs",
    r"\b(dil)\b": "heart",
    r"\b(dimag|dimaag)\b": "brain",
}

# Cross-lingual biomedical concept bridge (Hindi/Hinglish -> English biomedical anchors)
# Note: These are APPENDED to the normalized query, never replacing negation or structure.
BIOMEDICAL_CONCEPT_BRIDGE: Dict[str, str] = {
    "haldi": "turmeric curcumin",
    "हल्दी": "turmeric curcumin",
    "doodh": "milk",
    "दूध": "milk",
    "कैंसर": "cancer carcinoma",
    "कर्क": "cancer",
    "टीका": "vaccine vaccination",
    "टीकाकरण": "vaccination",
    "वैक्सीन": "vaccine",
    "कोविड": "covid-19 coronavirus",
    "कोरोना": "coronavirus covid-19",
    "मधुमेह": "diabetes mellitus",
    "madhumeh": "diabetes mellitus",
    "डायबिटीज": "diabetes",
    "इंसुलिन": "insulin",
    "एंटीबायोटिक": "antibiotic antibiotics",
    "सर्दी": "common cold viral",
    "जुकाम": "common cold",
    "sardi": "common cold",
    "बुखार": "fever antipyretic",
    "bukhar": "fever",
    "धूम्रपान": "smoking tobacco",
    "फेफड़ों": "lung pulmonary",
    "दिल": "heart cardiovascular",
    "हृदय": "heart cardiovascular",
    "व्यायाम": "exercise physical activity",
    "रक्तचाप": "blood pressure hypertension",
    "उच्च रक्तचाप": "hypertension",
    "चीनी": "sugar",
    "पानी": "water hydration",
    "गर्म": "hot warm",
    "garam": "hot warm",
    "pani": "water",
    "गुर्दे": "kidney renal",
    "किडनी": "kidney renal",
    "दवा": "medicine drug",
    "दवाई": "medicine drug",
    "dawai": "medicine drug",
    "इलाज": "treatment cure therapy",
    "ilaj": "treatment cure",
    "उपचार": "treatment therapy",
    "बीमारी": "disease illness",
    "bimari": "disease illness",
    "खांसी": "cough",
    "khansi": "cough",
    "संक्रमण": "infection",
    "गर्भावस्था": "pregnancy",
    "विटामिन": "vitamin",
    "पैरासिटामोल": "paracetamol acetaminophen",
    "एस्पिरिन": "aspirin",
    "गोमूत्र": "cow urine",
    "gomutra": "cow urine",
    "होम्योपैथी": "homeopathy",
    "अदरक": "ginger",
    "adrak": "ginger",
    "लहसुन": "garlic",
    "तुलसी": "tulsi holy basil",
    "शहद": "honey",
    "नीम": "neem",
    "अस्थमा": "asthma",
    "दमा": "asthma",
    "ऑटिज़्म": "autism",
    "डिप्रेशन": "depression",
    "तनाव": "stress",
    "नींद": "sleep insomnia",
    "मोटापा": "obesity",
    "theek": "cure treat",
    "khatam": "cure eliminate",
    "fayda": "benefit effective",
    "nuksan": "harm side effect",
    "bimari": "disease",
    "sehat": "health",
    "nahi": "not",
    "नहीं": "not",
}


def preprocess_basic(text: str) -> str:
    """Unicode NFKC normalization, URL/mention cleanup, Devanagari preservation."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[@#]\S+", " ", text)
    # Keep Devanagari (\u0900-\u097F), Latin, digits, decimal points, %, and basic punctuation
    text = re.sub(r"[^\w\s\u0900-\u097F\.,?!%-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_hinglish(text: str) -> str:
    """Applies phonetic & spelling normalization while preserving negation and numbers."""
    cleaned = preprocess_basic(text)
    for pattern, repl in HINGLISH_PHONETIC_MAP.items():
        cleaned = re.sub(pattern, repl, cleaned, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", cleaned).strip()


def bridge_multilingual_concepts(text: str) -> str:
    """
    Normalizes text and appends English biomedical concept anchors for Hindi/Hinglish
    tokens so cross-script queries can match English peer-reviewed abstracts.
    """
    normed = normalize_hinglish(text)
    tokens = set(re.findall(r"[\w\u0900-\u097F]+", normed))
    bridges = []
    for tok in sorted(tokens):
        if tok in BIOMEDICAL_CONCEPT_BRIDGE:
            bridges.append(BIOMEDICAL_CONCEPT_BRIDGE[tok])
    # Also check substring stems for Devanagari inflections
    for key_term, eng_anchor in BIOMEDICAL_CONCEPT_BRIDGE.items():
        if len(key_term) >= 3 and key_term in normed and eng_anchor not in bridges:
            bridges.append(eng_anchor)
    if bridges:
        return f"{normed} {' '.join(bridges)}".strip()
    return normed
