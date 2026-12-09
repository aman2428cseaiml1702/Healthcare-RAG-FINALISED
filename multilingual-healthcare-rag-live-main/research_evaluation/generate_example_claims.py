"""
Generate Example Multilingual Claims Table (Table 5)
===================================================
Produces example_multilingual_claims.csv, .md, and .tex in research_evaluation/phase2/.
"""

import pandas as pd
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHASE2_DIR = HERE / "phase2"
PHASE2_DIR.mkdir(parents=True, exist_ok=True)


def df_to_markdown_manual(df_in: pd.DataFrame) -> str:
    headers = [str(c) for c in df_in.columns]
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for _, row in df_in.iterrows():
        r_str = [str(val) for val in row.values]
        lines.append("| " + " | ".join(r_str) + " |")
    return "\n".join(lines) + "\n"


examples = [
    {
        "Claim ID": "TC300_001",
        "Language": "English",
        "Healthcare Claim": "Smoking causes lung cancer",
        "Clinical Domain": "Oncology / Pulmonology",
        "Ground Truth Verdict": "Supported",
        "Clinical Evidence Excerpt": "Cigarette smoking is the predominant etiology of bronchogenic carcinoma, accounting for >85% of global cases...",
        "Authoritative Source": "NCBI PubMed / WHO",
        "Clinical Stance": "Entails (Supports)"
    },
    {
        "Claim ID": "TC300_002",
        "Language": "English",
        "Healthcare Claim": "Vaccines cause autism in children",
        "Clinical Domain": "Pediatrics / Immunology",
        "Ground Truth Verdict": "Refuted",
        "Clinical Evidence Excerpt": "Extensive multi-center epidemiological cohort studies involving millions of children confirm no causal association between MMR vaccination and autism spectrum disorders...",
        "Authoritative Source": "CDC / Cochrane Library",
        "Clinical Stance": "Contradicts (Refutes)"
    },
    {
        "Claim ID": "TC300_006",
        "Language": "English",
        "Healthcare Claim": "Eating dark chocolate every day prevents Alzheimer disease",
        "Clinical Domain": "Neurology / Nutrition",
        "Ground Truth Verdict": "Uncertain",
        "Clinical Evidence Excerpt": "While cocoa flavanols exhibit cellular antioxidant properties in vitro, randomized controlled human trials demonstrating primary prevention of Alzheimer dementia are lacking...",
        "Authoritative Source": "HealthFC / Cochrane",
        "Clinical Stance": "Inconclusive (Uncertain)"
    },
    {
        "Claim ID": "TC300_101",
        "Language": "Hindi",
        "Healthcare Claim": "धूम्रपान से फेफड़ों का कैंसर होता है",
        "Clinical Domain": "कर्क रोग / श्वसन तंत्र",
        "Ground Truth Verdict": "Supported",
        "Clinical Evidence Excerpt": "तंबाकू का धुआं कार्सिनोजेन्स युक्त होता है जो फेफड़ों के ऊतकों को क्षतिग्रस्त कर कैंसरकारी उत्परिवर्तन उत्पन्न करता है...",
        "Authoritative Source": "ICMR / KGMU Lucknow",
        "Clinical Stance": "Entails (Supports)"
    },
    {
        "Claim ID": "TC300_116",
        "Language": "Hindi",
        "Healthcare Claim": "हल्दी दूध कैंसर ठीक करता है",
        "Clinical Domain": "ऑन्कोलॉजी / पोषण",
        "Ground Truth Verdict": "Refuted",
        "Clinical Evidence Excerpt": "हल्दी में मौजूद करक्यूमिन प्रयोगशाला परीक्षणों में कुछ जैविक गतिविधि दिखाता है, परंतु यह मानव शरीर में कैंसर का संपूर्ण इलाज नहीं करता...",
        "Authoritative Source": "ICMR Guidelines / WHO",
        "Clinical Stance": "Contradicts (Refutes)"
    },
    {
        "Claim ID": "TC300_201",
        "Language": "Hinglish",
        "Healthcare Claim": "Smoking karne se lung cancer hota hai",
        "Clinical Domain": "Oncology / Pulmonology",
        "Ground Truth Verdict": "Supported",
        "Clinical Evidence Excerpt": "Cigarette smoke contains over 70 known carcinogens that directly damage pulmonary DNA, causing malignant transformation...",
        "Authoritative Source": "PubMed / KGMU",
        "Clinical Stance": "Entails (Supports)"
    },
    {
        "Claim ID": "TC300_221",
        "Language": "Hinglish",
        "Healthcare Claim": "Haldi doodh cancer ko theek karta hai",
        "Clinical Domain": "Oncology / Traditional",
        "Ground Truth Verdict": "Refuted",
        "Clinical Evidence Excerpt": "Curcumin demonstrates antioxidant properties in vitro, but clinical pharmacokinetic trials confirm low bioavailability and zero curative efficacy in human malignancies...",
        "Authoritative Source": "PubMed / MSKCC",
        "Clinical Stance": "Contradicts (Refutes)"
    },
    {
        "Claim ID": "TC300_223",
        "Language": "Hinglish",
        "Healthcare Claim": "Sugar khane se diabetes hota hai",
        "Clinical Domain": "Endocrinology / Metabolism",
        "Ground Truth Verdict": "Supported",
        "Clinical Evidence Excerpt": "Excessive intake of sugar-sweetened beverages drives hepatic lipogenesis, visceral adiposity, and insulin resistance, significantly elevating type 2 diabetes risk...",
        "Authoritative Source": "ADA / Cochrane",
        "Clinical Stance": "Entails (Supports)"
    },
    {
        "Claim ID": "TC300_026",
        "Language": "English",
        "Healthcare Claim": "India won the cricket match yesterday",
        "Clinical Domain": "Non-Health (Sports)",
        "Ground Truth Verdict": "Non-Health",
        "Clinical Evidence Excerpt": "Query intercepted by domain filtering guardrail; zero clinical entities detected.",
        "Authoritative Source": "System Guardrail",
        "Clinical Stance": "Non-Medical Exit"
    }
]

df = pd.DataFrame(examples)
df.to_csv(PHASE2_DIR / "example_multilingual_claims.csv", index=False)
with open(PHASE2_DIR / "example_multilingual_claims.md", "w", encoding="utf-8") as f:
    f.write(df_to_markdown_manual(df))
df.to_latex(PHASE2_DIR / "example_multilingual_claims.tex", index=False)
print("  [SAVED] example_multilingual_claims.csv / md / tex")


if __name__ == "__main__":
    pass
