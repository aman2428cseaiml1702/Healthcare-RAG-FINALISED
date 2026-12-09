"""Reproducible curated-retrieval diagnostics on the legacy candidate suites."""

import argparse
import hashlib
import importlib.metadata as metadata
import json
import pickle
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import yaml
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from research_evaluation.advanced_leakage_analysis import audit, key
from research_evaluation.lexical_baselines import Bm25, Tfidf, tokens
from src.health_classifier import is_health_related
from src.preprocessing import preprocess_text
from src.verdict_engine import assess_verdict_and_risk

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LABELS = {
    "supported": "Supported", "refuted": "Refuted",
    "uncertain": "Uncertain", "uncertain / insufficient evidence": "Uncertain",
    "no relevant evidence": "No Relevant Evidence",
    "non-health": "Non-Health", "non-health claim": "Non-Health",
}


def load_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


class Dense:
    def __init__(self, spec, texts, device, batch_size, cache):
        import faiss
        import torch
        from huggingface_hub import model_info
        from sentence_transformers import SentenceTransformer
        from transformers import AutoModel, AutoTokenizer

        start = time.perf_counter()
        model_id = spec["model_id"]
        self.revision = model_info(model_id, timeout=15).sha
        self.device = device
        self.batch_size = batch_size
        self.prefix_query = spec["prefix_query"]
        self.prefix_passage = spec["prefix_passage"]
        self.torch = torch
        self.manual = spec["type"] == "transformer"
        if self.manual:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=self.revision)
            self.model = AutoModel.from_pretrained(model_id, revision=self.revision).to(device).eval()
        else:
            self.model = SentenceTransformer(model_id, revision=self.revision, device=device)
        self.load_s = time.perf_counter() - start
        digest = hashlib.sha256(json.dumps([model_id, self.revision, spec, texts, device, batch_size],
                                           ensure_ascii=False).encode()).hexdigest()
        path = cache / (digest + ".npy")
        start = time.perf_counter()
        self.embedding_cache_hit = path.exists()
        if self.embedding_cache_hit:
            vectors = np.load(path, allow_pickle=False)
        else:
            vectors = self.encode(texts, self.prefix_passage)
            temporary = path.with_suffix(".tmp.npy")
            np.save(temporary, vectors, allow_pickle=False)
            temporary.replace(path)
        self.embedding_s = None if self.embedding_cache_hit else time.perf_counter() - start
        start = time.perf_counter()
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.index_s = time.perf_counter() - start
        self.raw_vector_bytes = vectors.nbytes
        self.serialized_bytes = len(faiss.serialize_index(self.index))

    def encode(self, texts, prefix):
        inputs = [prefix + text for text in texts]
        if not self.manual:
            return self.model.encode(inputs, batch_size=self.batch_size, normalize_embeddings=True,
                                     show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        outputs = []
        with self.torch.inference_mode():
            for offset in range(0, len(inputs), self.batch_size):
                batch = self.tokenizer(inputs[offset:offset + self.batch_size], padding=True,
                                       truncation=True, return_tensors="pt").to(self.device)
                mask = batch.attention_mask.unsqueeze(-1)
                hidden = self.model(**batch).last_hidden_state
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                outputs.append(self.torch.nn.functional.normalize(pooled).cpu().numpy())
        return np.concatenate(outputs).astype(np.float32)

    def rank(self, claim, k):
        start = time.perf_counter()
        query = self.encode([claim], self.prefix_query)
        embed_ms = (time.perf_counter() - start) * 1000
        scores, indices = self.index.search(query, min(k, self.index.ntotal))
        return indices[0], scores[0], embed_ms


def metrics(frame):
    true, pred = frame.reference_verdict, frame.predicted_verdict
    classes = sorted(set(true) | set(pred))
    p, r, f, _ = precision_recall_fscore_support(true, pred, labels=classes,
                                                 average="macro", zero_division=0)
    _, _, weighted, _ = precision_recall_fscore_support(true, pred, average="weighted",
                                                         zero_division=0)
    correct = int((true == pred).sum())
    answered = ~pred.isin(["No Relevant Evidence", "Non-Health"])
    return dict(n=len(frame), correct=correct, incorrect=len(frame)-correct,
                accuracy=accuracy_score(true, pred), macro_precision=p, macro_recall=r,
                macro_f1=f, weighted_f1=weighted, domain_accuracy=accuracy_score(
                    true.ne("Non-Health"), frame.predicted_health),
                coverage=answered.mean(), abstention_rate=(~answered).mean(),
                answered_accuracy=(true[answered] == pred[answered]).mean(),
                incorrect_answer_rate=(answered & (true != pred)).mean())


def predictions(engine, corpus, suites, model, k, lexical):
    evidence = corpus.to_dict("records")
    rows = []
    for suite, claims in suites.items():
        for row in claims.itertuples(index=False):
            start = time.perf_counter()
            cleaned = preprocess_text(row.claim)
            health = is_health_related(cleaned)
            retrieved = []
            embed_ms = None
            retrieval_ms = None
            if cleaned and health:
                retrieval_start = time.perf_counter()
                if lexical:
                    scores = engine.scores(cleaned)
                    indices = np.argsort(-scores, kind="stable")[:k]
                    top = scores[indices]
                else:
                    indices, top, embed_ms = engine.rank(cleaned, k)
                retrieval_ms = (time.perf_counter() - retrieval_start) * 1000 - (embed_ms or 0)
                retrieved = [
                    dict(evidence[index], similarity_score=float(score))
                    for index, score in zip(indices, top)
                ]
            if not health:
                verdict = "Non-Health"
            else:
                # Lexical diagnostic: strictly positive raw score is eligible.
                # Equal unit values deliberately express eligibility, not cosine or probability.
                eligible = ([dict(item, similarity_score=1.0) for item in retrieved
                             if item["similarity_score"] > 0] if lexical else retrieved)
                verdict = LABELS[assess_verdict_and_risk(row.claim, eligible)["verdict"].casefold()]
            rows.append(dict(suite=suite, model=model, claim_id=row.claim_id,
                             language=row.language, reference_verdict=LABELS[row.actual_verdict.casefold()],
                             predicted_verdict=verdict, predicted_health=health,
                             evidence_ids=json.dumps([item["id"] for item in retrieved]),
                             raw_scores=json.dumps([item["similarity_score"] for item in retrieved]),
                             latency_ms=(time.perf_counter() - start) * 1000,
                             query_embedding_ms=embed_ms, retrieval_ms=retrieval_ms))
    return pd.DataFrame(rows)


def profile(corpus, suites, out):
    profile_rows = []
    breakdown = []
    for name, frame, claim_col, text_col, label_col in [
        ("corpus", corpus, "claim_topic", "evidence_text", "stance"),
        *[(name, frame, "claim", "ground_truth_evidence", "actual_verdict")
          for name, frame in suites.items()],
    ]:
        keys = frame[claim_col].map(key)
        conflicts = frame.loc[keys.ne("")].assign(key=keys).groupby("key")[label_col].nunique()
        for field in frame:
            missing = int(frame[field].str.strip().eq("").sum())
            profile_rows.append(dict(dataset=name, field=field, statistic="missing", value=missing))
        for measure, value in {
            "rows": len(frame), "unique_normalized_claim_strings": keys[keys.ne("")].nunique(),
            "normalized_duplicate_rows_beyond_first": int(keys[keys.ne("")].duplicated().sum()),
            "exact_duplicate_rows_excluding_id": int(frame.iloc[:, 1:].duplicated().sum()),
            "conflicting_normalized_label_keys": int((conflicts > 1).sum()),
        }.items():
            profile_rows.append(dict(dataset=name, field=claim_col, statistic=measure, value=value))
        for field in [claim_col, text_col]:
            tokenized = frame[field].map(tokens)
            values = tokenized.map(len).describe().to_dict()
            values["vocabulary"] = len({token for row in tokenized for token in row})
            for statistic, value in values.items():
                profile_rows.append(dict(dataset=name, field=field, statistic=statistic, value=value))
        source_col = "source" if name == "corpus" else "ground_truth_source"
        for fields in [[source_col, label_col], ["language", label_col]]:
            for (group, label), count in frame.groupby(fields).size().items():
                breakdown.append(dict(dataset=name, dimension=fields[0], group=group,
                                      label=label, count=count))
    pd.DataFrame(profile_rows).to_csv(out / "dataset_statistics.csv", index=False)
    pd.DataFrame(breakdown).to_csv(out / "dataset_composition.csv", index=False)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu or cuda")
    cli.add_argument("--output", type=Path, default=HERE / "phase2")
    cli.add_argument("--models", nargs="+", help="Select config model keys or TF-IDF and BM25")
    cli.add_argument("--refresh", action="store_true")
    args = cli.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "cache"
    cache.mkdir(exist_ok=True)
    config = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8-sig"))
    settings = config["phase2"]
    paths = {key: ROOT / config["datasets"][key] for key in
             ["curated_evidence_csv", "test_cases_35_csv", "expanded_test_300_csv"]}
    hashes = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}
    packages = {name: metadata.version(name) for name in
                ["numpy", "pandas", "scikit-learn", "regex", "rank-bm25", "psutil",
                 "torch", "transformers", "sentence-transformers", "faiss-cpu"]}
    manifest = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
                    platform=platform.platform(), cpu=platform.processor(), ram_bytes=psutil.virtual_memory().total,
                    device=args.device, input_sha256=hashes, dependencies=packages, config=config,
                    evaluated_models=args.models)
    (out / "execution_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    evidence = load_csv(paths["curated_evidence_csv"])
    if evidence.id.duplicated().any():
        raise ValueError("Evidence IDs must be unique")
    suites = {"legacy35": load_csv(paths["test_cases_35_csv"]),
              "legacy300": load_csv(paths["expanded_test_300_csv"])}
    source = evidence.source.str.contains("MEDIQ", case=False)
    profile(evidence, suites, out)
    corpus, leakage, near = audit(evidence, suites, settings["near_duplicate_threshold"])
    retained_ids = set(corpus.id)
    corpus = corpus.loc[~corpus.id.isin(evidence.loc[source, "id"])].reset_index(drop=True)
    leakage.update(corpus_rows=len(evidence), mediq_quarantined=len(retained_ids)-len(corpus),
                   indexed_rows=len(corpus))
    (out / "leakage_summary.json").write_text(json.dumps(leakage, indent=2), encoding="utf-8")
    pd.DataFrame(near, columns=["suite", "claim_id", "evidence_id"]).to_csv(
        out / "near_duplicate_review.csv", index=False)
    for suite, table in suites.items():
        worksheet = table[["claim_id", "language"]].copy()
        worksheet.insert(0, "suite", suite)
        for column in ["reviewer_id", "reviewed_label", "source_identifier", "claim_group_id",
                       "split", "clinical_risk", "privacy_clearance", "notes"]:
            worksheet[column] = ""
        worksheet.to_csv(out / (suite + "_annotation_worksheet.csv"), index=False)

    models = dict(config["models"], **{"TF-IDF": None, "BM25": None})
    if args.models and set(args.models) - set(models):
        cli.error("Unknown model selection")
    completed = []
    statuses = []
    process = psutil.Process()
    texts = corpus.evidence_text.tolist()
    k = settings["top_k"]
    for name, spec in models.items():
        if args.models and name not in args.models:
            continue
        print(f"Running {name}", flush=True)
        digest = hashlib.sha256(json.dumps([hashes, settings, name, spec, args.device, packages,
                                           platform.platform(), *[
                                               hashlib.sha256(path.read_bytes()).hexdigest()
                                               for path in [Path(__file__), HERE / "lexical_baselines.py",
                                                            HERE / "advanced_leakage_analysis.py",
                                                            ROOT / "src" / "preprocessing.py",
                                                            ROOT / "src" / "health_classifier.py",
                                                            ROOT / "src" / "verdict_engine.py"]
                                           ]], sort_keys=True).encode()).hexdigest()
        checkpoint = cache / (digest + ".json")
        if checkpoint.exists() and not args.refresh:
            saved = json.loads(checkpoint.read_text(encoding="utf-8"))
            completed.append(pd.DataFrame(saved["predictions"]))
            statuses.append(saved["status"])
            continue
        timing = {}
        try:
            begin = time.perf_counter()
            if spec is not None:
                engine = Dense(spec, texts, args.device, config["hyperparameters"]["batch_size"], cache)
                timing.update(model_revision=engine.revision, model_load_s=engine.load_s,
                              corpus_embedding_s=engine.embedding_s, index_build_s=engine.index_s,
                              raw_vector_bytes=engine.raw_vector_bytes,
                              serialized_index_bytes=engine.serialized_bytes,
                              embedding_cache_hit=engine.embedding_cache_hit)
            else:
                engine = Tfidf(texts) if name == "TF-IDF" else Bm25(texts, **settings["bm25"])
                timing.update(index_build_s=time.perf_counter()-begin,
                              serialized_index_bytes=len(pickle.dumps(engine, protocol=5)))
                if name == "TF-IDF":
                    timing.update(word_vocabulary=len(engine.word.vocabulary_),
                                  character_vocabulary=len(engine.char.vocabulary_))
                else:
                    timing["word_vocabulary"] = engine.vocabulary_size
            timing["rss_after_build_bytes"] = process.memory_info().rss
            predicted = predictions(engine, corpus, suites, name, k, spec is None)
            timing.update(mean_query_embedding_ms=predicted.query_embedding_ms.mean(),
                          mean_retrieval_ms=predicted.retrieval_ms.mean(),
                          median_latency_ms=predicted.latency_ms.median(),
                          p95_latency_ms=predicted.latency_ms.quantile(0.95),
                          rss_after_evaluation_bytes=process.memory_info().rss)
            status = dict(model=name, status="legacy diagnostic", reason="", **timing)
            temporary = checkpoint.with_suffix(".tmp")
            temporary.write_text(json.dumps(dict(status=status, predictions=json.loads(
                predicted.to_json(orient="records")))), encoding="utf-8")
            temporary.replace(checkpoint)
            completed.append(predicted)
            statuses.append(status)
            del engine
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            print(reason, flush=True)
            statuses.append(dict(model=name, status="unavailable", reason=reason, **timing))
    pd.DataFrame(statuses).to_csv(out / "computational_efficiency.csv", index=False)
    if completed:
        rows = pd.concat(completed, ignore_index=True)
        rows.to_csv(out / "individual_predictions.csv", index=False)
        for dimensions, filename in [
            (["suite", "model"], "legacy_diagnostic_comparison.csv"),
            (["suite", "model", "language"], "language_wise_results.csv"),
        ]:
            records = []
            for group, frame in rows.groupby(dimensions):
                records.append(dict(zip(dimensions, group), **metrics(frame)))
            pd.DataFrame(records).to_csv(out / filename, index=False)


if __name__ == "__main__":
    main()

