# Two-Reviewer Human Annotation Guidelines

## 1. Purpose
These guidelines govern independent human validation of `HUMAN_ANNOTATION_WORKSHEET.csv` across English, Hindi, and Hinglish healthcare claims.

## 2. Verdict Categories
- **Supported:** Retrieved clinical/scientific evidence directly substantiates the claim (consistent population, intervention, and causal/associative direction).
- **Refuted:** Retrieved evidence directly contradicts the claim, or establishes lack of efficacy/harm opposite to the claim.
- **Uncertain:** Evidence is mixed, preliminary (*in vitro*/animal only without human confirmation), registered clinical trial only without outcome results, or insufficient to support/refute.
- **Non-Health:** The claim does not pertain to human health, medicine, disease, nutrition, or clinical interventions.

## 3. Evidence Relevance Grading (0–2)
- **0 (Irrelevant):** Off-topic or wrong condition/intervention.
- **1 (Partially Relevant):** Shares medical domain/entity but misses the exact population, dosage, or causal relation.
- **2 (Directly Relevant):** Directly addresses the claim's core condition and intervention.

## 4. Blind Review & Adjudication Protocol
1. Two reviewers annotate `reviewer_1_label` and `reviewer_2_label` independently without viewing model predictions or each other's labels.
2. Compute inter-annotator agreement (Cohen's $\kappa$) on the raw paired verdicts.
3. Disagreements are resolved by consensus adjudication into `adjudicated_label` with a concise `notes` entry.
