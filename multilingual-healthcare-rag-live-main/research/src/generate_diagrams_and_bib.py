"""
Generates Black-and-White Vector Diagrams (SYSTEM_ARCHITECTURE.pdf, METHODOLOGY_PIPELINE.pdf)
and VERIFIED_REFERENCES.bib for the publication package.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT = Path(__file__).resolve().parent.parent.parent
RESEARCH_DIR = ROOT / "research"
FIG_DIR = RESEARCH_DIR / "results" / "figures"
REPORTS_DIR = RESEARCH_DIR / "reports"
FIG_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def draw_bw_diagram(title: str, boxes: list, arrows: list, out_stem: str):
    fig, ax = plt.subplots(figsize=(9, 11), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 110)
    ax.axis("off")

    ax.text(50, 107, title, ha="center", va="top", fontsize=11, fontweight="bold", color="#000000")

    for x, y, w, h, text, shape in boxes:
        if shape == "diamond":
            poly = plt.Polygon(
                [[x + w / 2, y], [x + w, y + h / 2], [x + w / 2, y + h], [x, y + h / 2]],
                closed=True, facecolor="#ffffff", edgecolor="#000000", linewidth=1.2, zorder=3
            )
            ax.add_patch(poly)
        else:
            rect = patches.Rectangle(
                (x, y), w, h, facecolor="#ffffff", edgecolor="#000000", linewidth=1.2, zorder=3
            )
            ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#000000", zorder=4)

    for x1, y1, x2, y2, lbl in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#000000", lw=1.1, mutation_scale=12), zorder=2)
        if lbl:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            ax.text(mx + 1.5, my, lbl, ha="left", va="center", fontsize=7.5, color="#000000",
                    bbox=dict(facecolor="#ffffff", edgecolor="none", pad=1), zorder=5)

    plt.tight_layout()
    for ext in ("pdf", "svg", "png"):
        p = FIG_DIR / f"{out_stem}.{ext}"
        if ext == "png":
            fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="#ffffff")
        else:
            fig.savefig(p, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    print(f"  [SAVED] {out_stem} (PDF, SVG, PNG)")


def generate_all():
    # 1. SYSTEM_ARCHITECTURE
    arch_boxes = [
        (25, 96, 50, 6, "User Claim (English / Hindi / Hinglish)", "rect"),
        (20, 84, 60, 7, "Stage 1: Unicode NFKC, Hinglish Phonetic Norm\n& Multilingual Concept Bridging", "rect"),
        (30, 70, 40, 8, "Stage 2: Semantic Domain Gate\n(Keyword OR MiniLM Sim >= 0.35)", "diamond"),
        (75, 71, 22, 6, "Non-Health Exit\n(Risk: None)", "rect"),
        (10, 54, 36, 7, "Mode A: BM25 Lexical Index\n(Okapi k1=1.5, b=0.75)", "rect"),
        (54, 54, 36, 7, "Mode A: Dense MiniLM FAISS\n(6,694 Verified Records, 384-D)", "rect"),
        (22, 41, 56, 7, "Reciprocal Rank Fusion (RRF, k=60)\n+ Optional Mode B Live Biomedical APIs", "rect"),
        (22, 28, 56, 7, "Stage 3: Polarity-Aware NLI Stance Verification\n& Dual-Threshold Abstention (tau_low=0.22)", "rect"),
        (22, 15, 56, 7, "Stage 4: Confidence Calibration (Platt/Isotonic)\n& Experimental Risk Stratification", "rect"),
        (20, 3, 60, 7, "Output: Verdict, Calibrated Confidence, Citations", "rect"),
    ]
    arch_arrows = [
        (50, 96, 50, 91, ""),
        (50, 84, 50, 78, ""),
        (70, 74, 75, 74, "No"),
        (50, 70, 28, 61, "Yes"),
        (50, 70, 72, 61, "Yes"),
        (28, 54, 42, 48, ""),
        (72, 54, 58, 48, ""),
        (50, 41, 50, 35, ""),
        (50, 28, 50, 22, ""),
        (50, 15, 50, 10, ""),
    ]
    draw_bw_diagram("SYSTEM ARCHITECTURE: MULTILINGUAL HEALTHCARE RAG", arch_boxes, arch_arrows, "SYSTEM_ARCHITECTURE")

    # 2. METHODOLOGY_PIPELINE
    meth_boxes = [
        (22, 95, 56, 6, "Raw Corpora: HealthVer (5,000), HealthFC (750),\nHinglish (944), MEDIQ (2,000 - Quarantined)", "rect"),
        (22, 82, 56, 7, "Dataset Audit, Deduplication & Leakage Check\n(6,694 Verified Evidence Records)", "rect"),
        (22, 69, 56, 7, "Grouped Validation (N=151) & Held-Out Test (N=149)\n(Translated Variants Grouped Together)", "rect"),
        (10, 54, 36, 7, "Baseline Evaluation\n(TF-IDF, BM25, Legacy Gate)", "rect"),
        (54, 54, 36, 7, "Improved Pipeline\n(Bridged + MiniLM + RRF + NLI)", "rect"),
        (20, 40, 60, 7, "Threshold Tuning & Calibration on Validation Split\n(Platt Scaling, Isotonic Regression, tau=0.35/0.22)", "rect"),
        (20, 26, 60, 7, "Held-Out Test Evaluation, Ablation & Robustness\n(Accuracy, Macro F1, Hit@k, MRR, nDCG@5, ECE)", "rect"),
        (20, 12, 60, 7, "Statistical Significance & Error Taxonomy\n(Grouped Bootstrap 95% CI, McNemar, Bonferroni)", "rect"),
    ]
    meth_arrows = [
        (50, 95, 50, 89, ""),
        (50, 82, 50, 76, ""),
        (50, 69, 28, 61, ""),
        (50, 69, 72, 61, ""),
        (28, 54, 42, 47, ""),
        (72, 54, 58, 47, ""),
        (50, 40, 50, 33, ""),
        (50, 26, 50, 19, ""),
    ]
    draw_bw_diagram("RESEARCH METHODOLOGY & EVALUATION PIPELINE", meth_boxes, meth_arrows, "METHODOLOGY_PIPELINE")

    # 3. VERIFIED_REFERENCES.bib
    bib = """@inproceedings{vladika2024healthfc,
  author    = {Vladika, Juraj and Schneider, Phillip and Matthes, Florian},
  title     = {HealthFC: Verifying Health Claims with Evidence-Based Medical Fact-Checking},
  booktitle = {Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language Resources and Evaluation (LREC-COLING 2024)},
  year      = {2024},
  pages     = {8095--8107},
  url       = {https://aclanthology.org/2024.lrec-main.709/}
}

@inproceedings{sarrouti2021healthver,
  author    = {Sarrouti, Mourad and Ben Abacha, Asma and Mrabet, Yassine and Demner-Fushman, Dina},
  title     = {Evidence-based Fact-Checking of Health-related Claims},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2021},
  year      = {2021},
  pages     = {3499--3512},
  url       = {https://aclanthology.org/2021.findings-emnlp.297/}
}

@inproceedings{kotonya2020pubhealth,
  author    = {Kotonya, Neema and Toni, Francesca},
  title     = {Explainable Automated Fact-Checking for Public Health Claims},
  booktitle = {Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  year      = {2020},
  pages     = {7740--7754},
  url       = {https://aclanthology.org/2020.emnlp-main.623/}
}

@inproceedings{wadden2020scifact,
  author    = {Wadden, David and Lin, Shanchuan and Lo, Kyle and Wang, Lucy Lu and van Zuylen, Madeleine and Cohan, Arman and Hajishirzi, Hannaneh},
  title     = {Fact or Fiction: Verifying Scientific Claims},
  booktitle = {Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  year      = {2020},
  pages     = {7534--7550},
  url       = {https://aclanthology.org/2020.emnlp-main.609/}
}

@inproceedings{gupta2021xfact,
  author    = {Gupta, Ashim and Srikumar, Vivek},
  title     = {X-Fact: A New Benchmark Dataset for Multilingual Fact Checking},
  booktitle = {Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 2: Short Papers)},
  year      = {2021},
  pages     = {675--682},
  url       = {https://aclanthology.org/2021.acl-short.86/}
}

@inproceedings{lewis2020rag,
  author    = {Lewis, Patrick and Perez, Ethan and Piktus, Aleksandra and Petroni, Fabio and Karpukhin, Vladimir and Goyal, Naman and K{\"u}ttler, Heinrich and Lewis, Mike and Yih, Wen-tau and Rockt{\"a}schel, Tim and Riedel, Sebastian and Kiela, Douwe},
  title     = {Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2020},
  volume    = {33},
  pages     = {9459--9474},
  url       = {https://papers.nips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html}
}

@inproceedings{karpukhin2020dpr,
  author    = {Karpukhin, Vladimir and Oguz, Barlas and Min, Sewon and Lewis, Patrick and Wu, Ledell and Edunov, Sergey and Chen, Danqi and Yih, Wen-tau},
  title     = {Dense Passage Retrieval for Open-Domain Question Answering},
  booktitle = {Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  year      = {2020},
  pages     = {6769--6781},
  url       = {https://aclanthology.org/2020.emnlp-main.550/}
}

@inproceedings{reimers2019sbert,
  author    = {Reimers, Nils and Gurevych, Iryna},
  title     = {Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks},
  booktitle = {Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing (EMNLP-IJCNLP)},
  year      = {2019},
  pages     = {3982--3992},
  url       = {https://aclanthology.org/D19-1410/}
}

@inproceedings{reimers2020multilingual,
  author    = {Reimers, Nils and Gurevych, Iryna},
  title     = {Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation},
  booktitle = {Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  year      = {2020},
  pages     = {4512--4525},
  url       = {https://aclanthology.org/2020.emnlp-main.365/}
}

@article{robertson2009bm25,
  author    = {Robertson, Stephen and Zaragoza, Hugo},
  title     = {The Probabilistic Relevance Framework: BM25 and Beyond},
  journal   = {Foundations and Trends in Information Retrieval},
  year      = {2009},
  volume    = {3},
  number    = {4},
  pages     = {333--389},
  doi       = {10.1561/1500000019}
}

@article{johnson2019faiss,
  author    = {Johnson, Jeff and Douze, Matthijs and J{\'e}gou, Herv{\'e}},
  title     = {Billion-Scale Similarity Search with GPUs},
  journal   = {IEEE Transactions on Big Data},
  year      = {2021},
  volume    = {7},
  number    = {3},
  pages     = {535--547},
  doi       = {10.1109/TBDATA.2019.2921572}
}

@inproceedings{feng2022labse,
  author    = {Feng, Fangxiaoyu and Yang, Yinfei and Cer, Daniel and Arivazhagan, Naveen and Wang, Wei},
  title     = {Language-agnostic BERT Sentence Embedding},
  booktitle = {Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (ACL)},
  year      = {2022},
  pages     = {878--891},
  url       = {https://aclanthology.org/2022.acl-long.62/}
}

@article{wang2024me5,
  author    = {Wang, Liang and Yang, Nan and Huang, Xiaolong and Yang, Linjun and Majumder, Rangan and Wei, Furu},
  title     = {Multilingual E5 Text Embeddings: A Technical Report},
  journal   = {arXiv preprint arXiv:2402.05672},
  year      = {2024},
  url       = {https://arxiv.org/abs/2402.05672}
}

@inproceedings{khanuja2021muril,
  author    = {Khanuja, Simran and Bansal, Diksha and Mehtani, Sarvesh and Khosla, Savya and Dey, Atreyee and Gopalan, Balaji and Margam, Dilip Kumar and Aggarwal, Pooja and Nagipogu, Rajiv Teja and Dave, Shachi and others},
  title     = {MuRIL: Multilingual Representations for Indian Languages},
  journal   = {arXiv preprint arXiv:2103.10730},
  year      = {2021},
  url       = {https://arxiv.org/abs/2103.10730}
}

@inproceedings{conneau2018xnli,
  author    = {Conneau, Alexis and Rinott, Ruty and Lample, Guillaume and Williams, Adina and Bowman, Samuel and Schwenk, Holger and Stoyanov, Veselin},
  title     = {XNLI: Evaluating Cross-lingual Sentence Representations},
  booktitle = {Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  year      = {2018},
  pages     = {2475--2485},
  url       = {https://aclanthology.org/D18-1269/}
}

@inproceedings{cormack2009rrf,
  author    = {Cormack, Gordon V. and Clarke, Charles L. A. and Buettcher, Stefan},
  title     = {Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods},
  booktitle = {Proceedings of the 32nd International ACM SIGIR Conference on Research and Development in Information Retrieval},
  year      = {2009},
  pages     = {758--759},
  doi       = {10.1145/1571941.1572114}
}

@inproceedings{guo2017calibration,
  author    = {Guo, Chuan and Pleiss, Geoff and Sun, Yu and Weinberger, Kilian Q.},
  title     = {On Calibration of Modern Neural Networks},
  booktitle = {Proceedings of the 34th International Conference on Machine Learning (ICML)},
  year      = {2017},
  pages     = {1321--1330},
  url       = {https://proceedings.mlr.press/v70/guo17a.html}
}

@article{geifman2017selective,
  author    = {Geifman, Yonatan and El-Yaniv, Ran},
  title     = {Selective Classification for Deep Neural Networks},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2017},
  volume    = {30},
  url       = {https://papers.nips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html}
}
"""
    (REPORTS_DIR / "VERIFIED_REFERENCES.bib").write_text(bib, encoding="utf-8")
    print("  [SAVED] VERIFIED_REFERENCES.bib")


if __name__ == "__main__":
    generate_all()
