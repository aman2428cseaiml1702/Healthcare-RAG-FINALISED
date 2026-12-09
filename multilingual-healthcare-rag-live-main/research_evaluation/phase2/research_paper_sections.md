# Evidence-grounded multilingual healthcare verification

## Abstract

We audit an evidence retrieval and verdict pipeline for English, Hindi, and Hinglish. The knowledgebase contains 8,694 records. A review of the historical evaluator identified simulated retrieval, direct use of reference labels in one prediction path, and prefilled results for four dense retrievers. New TF-IDF and BM25 runs produce traceable predictions against candidate labels. Independent clinical annotation and a working dense runtime remain prerequisites for a comparative efficacy claim.

## Introduction and research contributions

Healthcare verification depends on matching the precise proposition to applicable scientific evidence. Multilingual and code-mixed input can alter coverage and increase ambiguity. The present study contributes an audit of data and metrics, two lexical baseline implementations, and a reproducible protocol for separating retrieval quality, domain filtering, and verdict classification. Research questions concern multilingual accuracy, sparse versus dense retrieval, computational efficiency, normalization, live evidence, abstention, and robustness.

## Related work

HealthFC provides an English–German health benchmark with medical verdicts and relevant evidence. HealthVer links COVID-19 claims to scientific evidence. PUBHEALTH studies public-health verification with explanations. SciFact pairs scientific claims with abstracts and rationales. X-Fact evaluates multilingual general-domain verification with search evidence. Dense passage retrieval and multilingual embedding distillation motivate neural comparators, while BM25 provides a lexical comparator. The specific research question here is how English, Hindi, and Hinglish end-to-end verdicts change across retrieval modes under the same annotation and evaluation protocol. [HealthFC](https://aclanthology.org/2024.lrec-main.709/) · [HealthVer](https://aclanthology.org/2021.findings-emnlp.297/) · [PUBHEALTH](https://aclanthology.org/2020.emnlp-main.623/) · [SciFact](https://aclanthology.org/2020.emnlp-main.609/) · [X-Fact](https://aclanthology.org/2021.acl-short.86/)

## Dataset construction and annotation

The corpus standardizes claim text, evidence, stance, source, and language across HealthFC, HealthVer, MEDIQ, and a Hinglish knowledgebase. The benchmark builder combines earlier claims, public dataset rows, and manually assembled examples. Some Hindi labels are assigned by answer keywords. Reviewer identities, article-level verification, translated claim groups, and adjudication records are incomplete. Independent readers should mark applicability, polarity and uncertainty against identified sources. Group related translations before assigning splits.

## Dataset description and statistical analysis

The four input sources contribute 750 HealthFC, 5,000 HealthVer, 2,000 MEDIQ, and 944 Hinglish records. The candidate suite contains 100 examples per language. All 35 preliminary claims recur under normalized matching in the expanded suite. Character n-gram screening found two evidence-to-claim candidate pairs for adjudication. The screening scope covers claim-topic strings and explicitly prefixed claims and leaves broader semantic overlap unresolved.

## Proposed methodology

The application preprocesses input, detects language, and filters healthcare queries. Multilingual embeddings support curated vector retrieval and live biomedical retrieval. A rule-based component uses retrieved stances, thresholds, and conflict checks to produce a verdict and assemble evidence-grounded explanations. Retrieval scores indicate textual matching. Evidence applicability and scientific strength require separate assessment. This system differs from architectures that jointly train a retriever and text generator. [Retrieval-Augmented Generation](https://papers.nips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html)

## Experimental setup and baseline approaches

The diagnostic comparison uses the same 6,694-document curated corpus, keyword domain gate, top-five retrieval depth, and stance engine. MEDIQ evidence is quarantined pending provenance clearance. TF-IDF combines word and character cosine. BM25 uses a positive-score eligibility rule independent of cosine thresholds. The dense baseline implementations use normalized dot products and FAISS, with attention-mask-aware pooling for mBERT and query and document prefixes for E5. Independent validation is required for score calibration.

## Experimental results

On the 300 candidate labels TF-IDF agreed on 59 cases and BM25 on 56. Both agreed on 15 of 35 preliminary cases. The keyword gate agreed with the corresponding domain labels on 151 of 300 and 34 of 35 claims. The suites share claims and their scores are descriptive. All five dense runs stopped before inference because Windows Application Control blocked a PyTorch DLL. The evidentiary basis for historical model performance is insufficient.

## Robustness and ablation analysis

A publishable robustness evaluation requires reviewed pairs for paraphrase and spelling tests, independently labelled negations, aligned language groups, and isolated unseen topics. Normalization and curated versus live retrieval should be compared within each group using a fixed scoring rule and frozen calibration.

## Discussion and qualitative error analysis

Executed predictions expose numerous gate disagreements before retrieval. Their prevalence motivates reporting both conditional retrieval performance and end-to-end errors. Gold evidence IDs are needed to determine whether incorrect verdicts follow evidence selection or downstream stance transfer. Candidate disagreement records include claim IDs, evidence IDs, ranks, and raw scores for local adjudication.

## Ethical considerations and limitations

Potential harms include incorrect reassurance, inappropriate escalation, and unequal performance across languages. Dated studies, incomplete evidence coverage and disagreement among studies constrain automated verdicts. Clinical records require verified permissions and anonymization. Live evidence experiments require privacy-cleared text. The intended use is evidence discovery and preliminary verification. Diagnosis and treatment require qualified professionals.

## Conclusion and future work

The historical model ranking is unsupported. The audit establishes executable lexical diagnostics and a path to evaluate dense baselines on a compatible runtime. Independent source-grounded annotations, relevance judgments, and group-level validation are needed before interpreting effect sizes, confidence intervals, or comparative performance.

## Bibliographical references

Vladika et al. (2024), Sarrouti et al. (2021), Kotonya and Toni (2020), Wadden et al. (2020), Gupta and Srikumar (2021), Lewis et al. (2020), Karpukhin et al. (2020), Reimers and Gurevych (2020), and Robertson and Zaragoza (2009). Bibliographic records accompany this draft.

