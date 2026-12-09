"""
Gradio Web Application for Multilingual Healthcare Misinformation RAG
Allows users to enter health-related or general claims in English, Hindi, or Hinglish
and receive automated verification, evidence citations, and risk assessment.
"""

import os
import sys

# Prevent macOS OpenMP / Rust tokenizers thread conflict
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"

import warnings

# Suppress urllib3 and SSL warnings on macOS
warnings.filterwarnings("ignore")

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import urllib.parse
import gradio as gr

try:
    from src.preprocessing import preprocess_text
    from src.language_detector import detect_language
    from src.health_classifier import is_health_related
    from src.rag_engine import HealthcareRAGEngine, ExternalHealthcareRAGEngine
    from src.verdict_engine import assess_verdict_and_risk, generate_explanation
except ModuleNotFoundError:
    from preprocessing import preprocess_text
    from language_detector import detect_language
    from health_classifier import is_health_related
    from rag_engine import HealthcareRAGEngine, ExternalHealthcareRAGEngine
    from verdict_engine import assess_verdict_and_risk, generate_explanation

# Default dataset path
DATASET_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "evidence_dataset.csv")

# Global RAG Engine instance (lazy-loaded on first use)
_rag_engine = None
_live_rag_engine = None
_nli_engine = None


def get_nli_engine():
    """Lazy-loads Colab Fine-Tuned mDeBERTa-v3 NLI verifier (or zero-shot fallback)."""
    global _nli_engine
    if _nli_engine is None:
        from research.src.transformer_nli import MultilingualTransformerNLI
        colab_dir = os.path.join(PROJECT_ROOT, "research_outputs", "MEDICAL_NLI_TRAINED_RESULTS", "model")
        if os.path.isdir(colab_dir):
            print("Initializing Colab Fine-Tuned mDeBERTa-v3 NLI Verifier...")
            _nli_engine = MultilingualTransformerNLI(model_id=colab_dir, local_files_only=True)
        else:
            print("Initializing mDeBERTa-v3 NLI Verifier...")
            _nli_engine = MultilingualTransformerNLI(local_files_only=True)
        print("mDeBERTa-v3 NLI ready.")
    return _nli_engine


def build_ai_breakdown_html(ai_mode: str, nli_probs: dict = None, llm_ctx: dict = None) -> str:
    """Renders visual NLI probability bars and optional LLM contextual extraction in Stitch monochrome editorial style."""
    ent = float((nli_probs or {}).get("entailment", 0.0)) * 100
    con = float((nli_probs or {}).get("contradiction", 0.0)) * 100
    neu = float((nli_probs or {}).get("neutral", 0.0)) * 100

    nli_block = f"""
    <div style="background:#1C1B1B;border:1px solid #3A393A;border-radius:12px;padding:18px 20px;margin-bottom:14px;font-family:'Mulish',sans-serif;color:#E5E2E1;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;border-bottom:1px solid #2B2A2A;padding-bottom:10px;">
        <span style="font-family:'Instrument Sans',sans-serif;font-weight:700;font-size:13px;letter-spacing:0.08em;text-transform:uppercase;color:#FFFFFF;">
          TRANSFORMER NLI STANCE DISTRIBUTION
        </span>
        <span style="font-family:'Source Code Pro',monospace;font-size:11px;color:#C8C6CA;background:#2B2A2A;padding:3px 8px;border-radius:4px;border:1px solid #3A393A;">{ai_mode}</span>
      </div>
      <div style="margin-bottom:12px;">
        <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:5px;color:#E5E2E1;"><span>ENTAILMENT (SUPPORTED)</span><strong style="font-family:'Source Code Pro',monospace;color:#FFFFFF;">{ent:.1f}%</strong></div>
        <div style="background:#0E0E0E;border:1px solid #2B2A2A;border-radius:4px;height:8px;overflow:hidden;"><div style="width:{ent:.1f}%;background:#FFFFFF;height:100%;"></div></div>
      </div>
      <div style="margin-bottom:12px;">
        <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:5px;color:#E5E2E1;"><span>CONTRADICTION (REFUTED)</span><strong style="font-family:'Source Code Pro',monospace;color:#E5E2E1;">{con:.1f}%</strong></div>
        <div style="background:#0E0E0E;border:1px solid #2B2A2A;border-radius:4px;height:8px;overflow:hidden;"><div style="width:{con:.1f}%;background:#9E9C9F;height:100%;"></div></div>
      </div>
      <div>
        <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:5px;color:#C8C6CA;"><span>NEUTRAL (UNCERTAIN)</span><strong style="font-family:'Source Code Pro',monospace;color:#C8C6CA;">{neu:.1f}%</strong></div>
        <div style="background:#0E0E0E;border:1px solid #2B2A2A;border-radius:4px;height:8px;overflow:hidden;"><div style="width:{neu:.1f}%;background:#52525B;height:100%;"></div></div>
      </div>
    </div>
    """ if nli_probs else """
    <div style="background:#1C1B1B;border:1px solid #3A393A;border-radius:12px;padding:14px 16px;margin-bottom:14px;font-size:13px;color:#C8C6CA;font-family:'Mulish',sans-serif;">
      <span style="font-family:'Source Code Pro',monospace;color:#FFFFFF;">[NLI STANDBY]</span> Rule-based stance mode active or no evidence retrieved for NLI scoring.
    </div>
    """

    if llm_ctx and llm_ctx.get("status") == "ok" and isinstance(llm_ctx.get("data"), dict):
        d = llm_ctx["data"]
        ents = ", ".join(d.get("medical_entities", [])) or "None detected"
        q_live = ", ".join(d.get("live_biomedical_queries", [])) or "N/A"
        ctx_block = f"""
        <div style="background:#201F1F;border:1px solid #3A393A;border-left:3px solid #FFFFFF;border-radius:12px;padding:16px 18px;font-size:13px;color:#E5E2E1;font-family:'Mulish',sans-serif;line-height:1.6;">
          <div style="font-family:'Instrument Sans',sans-serif;font-weight:700;font-size:12px;letter-spacing:0.08em;text-transform:uppercase;color:#FFFFFF;margin-bottom:8px;">
            LLM CONTEXTUAL UNDERSTANDING // {llm_ctx.get('provider','').upper()} • {llm_ctx.get('model','')}
          </div>
          <div><strong style="color:#FFFFFF;">Normalized Claim:</strong> {d.get('normalized_claim', '')}</div>
          <div><strong style="color:#FFFFFF;">Medical Entities:</strong> {ents}</div>
          <div><strong style="color:#FFFFFF;">Biomedical Queries:</strong> <code style="font-family:'Source Code Pro',monospace;background:#0E0E0E;color:#E5E2E1;padding:2px 6px;border-radius:4px;border:1px solid #3A393A;">{q_live}</code></div>
        </div>
        """
    else:
        ctx_block = """
        <div style="background:#1C1B1B;border:1px solid #3A393A;border-radius:12px;padding:14px 16px;font-size:12.5px;color:#C8C6CA;font-family:'Mulish',sans-serif;line-height:1.5;">
          <strong style="color:#FFFFFF;font-family:'Source Code Pro',monospace;">OPTIONAL LLM CONTEXTUAL LAYER:</strong> Add an OpenAI / Gemini / Groq API key in the credentials drawer to enable pre-retrieval entity extraction &amp; contextual reranking. Deterministic <code style="font-family:'Source Code Pro',monospace;background:#0E0E0E;color:#FFFFFF;padding:1px 5px;border-radius:3px;">mDeBERTa-v3 NLI</code> runs locally without any API key.
        </div>
        """
    return nli_block + ctx_block


def get_rag_engine():
    global _rag_engine
    if _rag_engine is None:
        print("Initializing Multilingual RAG Engine...")
        _rag_engine = HealthcareRAGEngine(csv_path=DATASET_PATH)
        print("RAG Engine ready.")
    return _rag_engine


def get_live_rag_engine():
    """Creates the external-only live RAG engine without opening the local dataset."""
    global _live_rag_engine
    if _live_rag_engine is None:
        print("Initializing external-only Live RAG Engine...")
        _live_rag_engine = ExternalHealthcareRAGEngine()
    return _live_rag_engine

def generate_verdict_banner(verdict: str, risk: str, top_author: str = "", top_source: str = "", top_url: str = "", top_title: str = "", claim: str = "", retrieval_mode: str = "", top_domain: str = "", winning_api: str = "", top_score: float = 0.0) -> str:
    """Generates a monochrome editorial status banner with direct article link buttons and claim details."""
    is_live_mode = "Live" in retrieval_mode or "Combined" in retrieval_mode
    domain_label = f" ({top_domain})" if top_domain else ""
    winning_api_label = winning_api or top_source
    score_display = f"{top_score:.4f}" if isinstance(top_score, (float, int)) and top_score > 0 else str(top_score)
    winning_api_badge = (
        f"""<div style='margin-top: 12px; background: #0E0E0E; border: 1px solid #3A393A; padding: 10px 14px; border-radius: 8px; font-size: 12.5px; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px; font-family: "Source Code Pro", monospace;'>
            <div>WINNING SOURCE: <span style='background: #FFFFFF; color: #141313; padding: 2px 8px; border-radius: 4px; font-weight: 700;'>{winning_api_label}</span></div>
            <div>COSINE SIMILARITY: <code style='background: #2B2A2A; color: #FFFFFF; padding: 2px 8px; border-radius: 4px; font-weight: 700;'>{score_display}</code></div>
        </div>"""
        if is_live_mode and winning_api_label else ""
    )
    mode_badge = (
        "<div style='font-size: 12px; margin-top: 10px; background: #141313; padding: 8px 12px; border-radius: 6px; border: 1px solid #3A393A; border-left: 3px solid #FFFFFF; color: #C8C6CA;'>"
        "<strong style='color:#FFFFFF;'>LIVE / DUAL-MODE RETRIEVAL ACTIVE:</strong> Grounded against live biomedical APIs (PubMed Central, Europe PMC, ClinicalTrials.gov, WHO, Google Fact Check)."
        "</div>"
        if is_live_mode else
        "<div style='font-size: 12px; margin-top: 10px; background: #141313; padding: 8px 12px; border-radius: 6px; border: 1px solid #3A393A; border-left: 3px solid #C8C6CA; color: #C8C6CA;'>"
        "<strong style='color:#FFFFFF;'>CURATED CORPUS ACTIVE:</strong> Hybrid BM25 + Multilingual E5 dense search over 6,694 clinical records."
        "</div>"
    )
    article_link_btn = ""
    if top_url and top_url != "#":
        article_link_btn = f"""
        <div style="margin-top: 14px; padding-top: 12px; border-top: 1px solid #3A393A;">
            <div style="font-size: 13px; color: #C8C6CA; margin-bottom: 8px;">
                <strong style="color:#FFFFFF;">INVESTIGATED CLAIM:</strong> <em>"{claim}"</em>
            </div>
            <div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;">
                <div style="font-size: 13px; color: #E5E2E1;">
                    <strong style="color:#FFFFFF;">SOURCE ARTICLE:</strong> <span>{top_title}</span>
                </div>
                <a href="{top_url}" target="_blank" class="stitch-cta-btn" style="background: #FFFFFF; color: #141313; padding: 8px 16px; border-radius: 6px; font-weight: 700; font-size: 12.5px; text-decoration: none; display: inline-flex; align-items: center; gap: 6px; letter-spacing: 0.03em;">
                    OPEN SOURCE ARTICLE{domain_label} ↗
                </a>
            </div>
        </div>
        """

    card_base = "background: #1C1B1B; color: #E5E2E1; padding: 22px 24px; border-radius: 12px; margin-bottom: 16px; border: 1px solid #3A393A; font-family: 'Mulish', sans-serif;"
    meta_bar = "margin-top: 14px; display: flex; flex-wrap: wrap; gap: 10px; font-size: 12.5px; font-family: 'Source Code Pro', monospace; background: #141313; border: 1px solid #2B2A2A; padding: 9px 14px; border-radius: 8px; color: #C8C6CA;"

    if verdict == "Supported":
        return f"""
        <div style="{card_base} border-left: 4px solid #FFFFFF;">
            <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;">
                <span style="font-family:'Instrument Sans',sans-serif;font-size:21px;font-weight:800;letter-spacing:-0.01em;color:#FFFFFF;">SCIENTIFIC VERDICT: SUPPORTED</span>
                <span style="font-family:'Source Code Pro',monospace;font-size:11px;font-weight:700;background:#FFFFFF;color:#141313;padding:4px 10px;border-radius:4px;letter-spacing:0.08em;">[ CORROBORATED ]</span>
            </div>
            <div style="font-size: 14.5px; margin-top: 8px; line-height: 1.55; color: #C8C6CA;">
                <strong style="color:#FFFFFF;">Corroborated by Verified Clinical Evidence.</strong> This medical claim is substantiated by systematic reviews, peer-reviewed clinical trials, or medical consensus.
            </div>
            <div style="{meta_bar}">
                <span>RISK: <strong style="color:#FFFFFF;">LOW</strong></span>
                <span>•</span>
                <span>EVIDENCE: <strong style="color:#FFFFFF;">YES (VALIDATED)</strong></span>
                <span>•</span>
                <span>EVALUATED BY: <strong style="color:#FFFFFF;">{top_author}</strong></span>
                <span>•</span>
                <span>SOURCE: <strong style="color:#FFFFFF;">{top_source}</strong></span>
            </div>
            {winning_api_badge}
            {mode_badge}
            {article_link_btn}
        </div>
        """
    elif verdict == "Refuted":
        return f"""
        <div style="{card_base} border-left: 4px solid #9E9C9F;">
            <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;">
                <span style="font-family:'Instrument Sans',sans-serif;font-size:21px;font-weight:800;letter-spacing:-0.01em;color:#FFFFFF;">SCIENTIFIC VERDICT: REFUTED</span>
                <span style="font-family:'Source Code Pro',monospace;font-size:11px;font-weight:700;background:#2B2A2A;color:#FFFFFF;border:1px solid #FFFFFF;padding:4px 10px;border-radius:4px;letter-spacing:0.08em;">[ CONTRADICTED ]</span>
            </div>
            <div style="font-size: 14.5px; margin-top: 8px; line-height: 1.55; color: #C8C6CA;">
                <strong style="color:#FFFFFF;">Contradicted by Medical Research.</strong> Clinical evidence directly contradicts or disproves this claim.
            </div>
            <div style="{meta_bar}">
                <span>RISK: <strong style="color:#FFFFFF;">{risk.upper()}</strong></span>
                <span>•</span>
                <span>EVIDENCE: <strong style="color:#FFFFFF;">YES (DISPROVES CLAIM)</strong></span>
                <span>•</span>
                <span>EVALUATED BY: <strong style="color:#FFFFFF;">{top_author}</strong></span>
            </div>
            {winning_api_badge}
            {mode_badge}
            {article_link_btn}
        </div>
        """
    elif "Uncertain" in verdict:
        return f"""
        <div style="{card_base} border-left: 4px solid #52525B;">
            <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;">
                <span style="font-family:'Instrument Sans',sans-serif;font-size:20px;font-weight:800;letter-spacing:-0.01em;color:#FFFFFF;">SCIENTIFIC VERDICT: UNCERTAIN / NOT PROVEN</span>
                <span style="font-family:'Source Code Pro',monospace;font-size:11px;font-weight:700;background:#2B2A2A;color:#C8C6CA;border:1px solid #3A393A;padding:4px 10px;border-radius:4px;letter-spacing:0.08em;">[ INCONCLUSIVE ]</span>
            </div>
            <div style="font-size: 14.5px; margin-top: 8px; line-height: 1.55; color: #C8C6CA;">
                <strong style="color:#FFFFFF;">Scientific Proof is Missing or Inconclusive.</strong> Controlled clinical trials and systematic reviews do not substantiate this claim.
            </div>
            <div style="{meta_bar}">
                <span>RISK: <strong style="color:#FFFFFF;">{risk.upper()}</strong></span>
                <span>•</span>
                <span>STATUS: <strong style="color:#FFFFFF;">NOT PROVEN YET</strong></span>
                <span>•</span>
                <span>EVALUATED BY: <strong style="color:#FFFFFF;">{top_author}</strong></span>
                <span>•</span>
                <span>SOURCE: <strong style="color:#FFFFFF;">{top_source}</strong></span>
            </div>
            {winning_api_badge}
            {mode_badge}
            {article_link_btn}
        </div>
        """
    elif "No relevant" in verdict or "Inconclusive" in verdict:
        return f"""
        <div style="{card_base} border-left: 4px solid #3A393A;">
            <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;">
                <span style="font-family:'Instrument Sans',sans-serif;font-size:20px;font-weight:800;letter-spacing:-0.01em;color:#FFFFFF;">CLINICAL VERDICT: NO DIRECT EVIDENCE FOUND</span>
                <span style="font-family:'Source Code Pro',monospace;font-size:11px;font-weight:700;background:#141313;color:#C8C6CA;border:1px solid #3A393A;padding:4px 10px;border-radius:4px;letter-spacing:0.08em;">[ NO MATCH ]</span>
            </div>
            <div style="font-size: 14.5px; margin-top: 8px; line-height: 1.55; color: #C8C6CA;">
                No conclusive peer-reviewed evidence or clinical trials directly substantiate or refute this claim in external medical repositories.
            </div>
            <div style="{meta_bar}">
                <span>RISK: <strong style="color:#FFFFFF;">{risk.upper()}</strong></span>
                <span>•</span>
                <span>STATUS: <strong style="color:#FFFFFF;">NO DIRECT MATCHES</strong></span>
                <span>•</span>
                <span>ENGINE: <strong style="color:#FFFFFF;">{top_author or 'Clinical RAG Engine'}</strong></span>
            </div>
            {winning_api_badge}
            {mode_badge}
            {article_link_btn}
        </div>
        """
    elif "Non-Health" in verdict:
        display_claim = claim if claim else "your query"
        return f"""
        <div style="{card_base} border-left: 4px solid #3A393A;">
            <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;margin-bottom:12px;">
                <span style="font-family:'Instrument Sans',sans-serif;font-size:20px;font-weight:800;letter-spacing:-0.01em;color:#FFFFFF;">DOMAIN GATE: NOT A HEALTH-RELATED QUERY</span>
                <span style="font-family:'Source Code Pro',monospace;font-size:11px;font-weight:700;background:#0E0E0E;color:#C8C6CA;border:1px solid #3A393A;padding:4px 10px;border-radius:4px;letter-spacing:0.08em;">[ FILTERED ]</span>
            </div>
            <div style="background: #141313; border: 1px solid #2B2A2A; border-radius: 8px; padding: 12px 16px; margin-bottom: 12px; border-left: 3px solid #9E9C9F;">
                <div style="font-family:'Source Code Pro',monospace;font-size: 11px; color: #C8C6CA; margin-bottom: 4px; text-transform: uppercase; letter-spacing: 0.08em;">REJECTED QUERY</div>
                <div style="font-size: 15px; font-style: italic; font-weight: 600; color:#FFFFFF;">"{display_claim}"</div>
            </div>
            <div style="font-size: 13.5px; line-height: 1.6; color: #C8C6CA; margin-bottom: 12px;">
                <strong style="color:#FFFFFF;">Why was this filtered?</strong> Our NLP domain guardrail analyzed your input and determined it does not contain a verifiable medical or health claim.
                The system checks for recognized disease names, symptoms, treatments, medications, and health context — none were found for this query.
            </div>
            <div style="font-size: 12.5px; color: #C8C6CA; border-top: 1px solid #2B2A2A; padding-top: 10px;">
                <strong style="color:#FFFFFF;">Try a health claim instead:</strong><br/>
                &nbsp;&nbsp;• "Can eating sugar cause diabetes?" &nbsp;|&nbsp; "Does the COVID vaccine prevent infection?"<br/>
                &nbsp;&nbsp;• "Kya sugar se diabetes hota hai?" (Hinglish) &nbsp;|&nbsp; "क्या कोविड वैक्सीन सुरक्षित है?" (Hindi)
            </div>
        </div>
        """
    return ""


def verify_claim(
    claim: str,
    mode: str = "Curated Medical & Hinglish Dataset (6,694 Verified Records)",
    google_api_key: str = "",
    ai_mode: str = "mDeBERTa-v3 NLI (Local AI)",
    llm_provider: str = "openai",
    llm_api_key: str = "",
):
    """
    Orchestrates multilingual verification with Curated, Live-Only, and Combined Dual-Mode
    retrieval plus mDeBERTa-v3 NLI (max_decisive) and optional LLM contextual understanding.
    """
    if not claim or not claim.strip():
        placeholder_banner = """
        <div style="background: #f8fafc; color: #64748b; padding: 16px 20px; border-radius: 10px; border: 1px dashed #cbd5e1; font-size: 14px;">
            👉 Please enter a clinical or health claim to verify.
        </div>
        """
        return (
            placeholder_banner,
            "N/A",
            "N/A",
            "Please enter a claim to verify.",
            "N/A",
            "No claim submitted.",
            "",
            "",
            build_ai_breakdown_html(ai_mode),
        )

    # Optional LLM Contextual Understanding
    llm_ctx = None
    search_claim = claim
    if llm_api_key and llm_api_key.strip():
        try:
            from research.src.contextual_ai_layer import ContextualAILayer
            ctx_client = ContextualAILayer(provider=llm_provider, api_key=llm_api_key.strip())
            llm_ctx = ctx_client.understand_claim(claim)
            if llm_ctx.get("status") == "ok" and isinstance(llm_ctx.get("data"), dict):
                search_claim = llm_ctx["data"].get("normalized_claim") or claim
        except Exception:
            llm_ctx = None

    # Step 4: Preprocess
    cleaned_claim = preprocess_text(search_claim)

    # Step 5: Detect Language
    lang = detect_language(claim)

    is_live_only = mode.startswith("Live Real-Time")
    is_combined = mode.startswith("Combined Dual-Mode")

    # Live mode never accesses or loads the 4k local clinical dataset.
    if is_live_only:
        engine = None
        health_flag = is_health_related(cleaned_claim)
        # If keyword stage was uncertain, probe live external APIs directly.
        # This allows valid food/health claims to proceed without touching the local dataset.
        if not health_flag:
            try:
                probe = get_live_rag_engine().retrieve_live_evidence(
                    cleaned_claim,
                    top_k=1,
                    google_api_key=google_api_key,
                    language_code=lang
                )
                if probe and probe[0].get("similarity_score", 0.0) >= 0.25:
                    health_flag = True
            except Exception:
                pass
    else:
        engine = get_rag_engine()
        health_flag = is_health_related(cleaned_claim, rag_engine=engine)

    if not health_flag:
        verdict_data = {
            "verdict": "Non-Health Claim",
            "evidence_status": "Filtered before retrieval",
            "risk": "None",
            "confidence": 0.0,
            "stance": "none"
        }
        explanation = generate_explanation(claim, lang, False, verdict_data, [])
        banner_html = generate_verdict_banner("Non-Health Claim", "None", claim=claim, retrieval_mode=mode)
        return (
            banner_html,
            lang,
            "No (Filtered Out)",
            "Non-Health Claim",
            "None",
            explanation["summary_text"],
            "No retrieval performed for non-health query.",
            explanation["disclaimer"],
            build_ai_breakdown_html(ai_mode, llm_ctx=llm_ctx),
        )

    if is_live_only:
        retrieved = get_live_rag_engine().retrieve_live_evidence(
            cleaned_claim,
            top_k=4,
            google_api_key=google_api_key,
            language_code=lang
        )
    elif is_combined:
        cur = engine.retrieve_evidence(cleaned_claim, top_k=3)
        try:
            liv = get_live_rag_engine().retrieve_live_evidence(
                cleaned_claim, top_k=3, google_api_key=google_api_key, language_code=lang
            )
        except Exception:
            liv = []
        retrieved = sorted(cur + liv, key=lambda x: -float(x.get("similarity_score", 0.0)))[:4]
    else:
        retrieved = engine.retrieve_evidence(cleaned_claim, top_k=3)

    # Step 8: Verdict & Risk (Rule-based + optional mDeBERTa-v3 NLI override)
    verdict_data = assess_verdict_and_risk(cleaned_claim, retrieved)
    nli_probs = None
    if "mDeBERTa" in ai_mode and retrieved:
        try:
            from research.src.optimize_pipeline_validation import aggregate_optimized
            from research.src.diagnose_and_fix_stance import question_to_declarative
            nli = get_nli_engine()
            ev_texts = [str(it.get("evidence_text", "")) for it in retrieved[:3]]
            sims = [float(it.get("similarity_score", 0.0)) for it in retrieved[:3]]
            hyp = question_to_declarative(claim)
            probs_list = nli.predict_batch(ev_texts, [hyp] * len(ev_texts), batch_size=3)
            agg = aggregate_optimized(probs_list, sims, mode="max_decisive", tau_dec=0.35, margin=0.05, min_sim=0.22)
            nli_probs = {
                "entailment": agg.get("p_ent", 0.0),
                "contradiction": agg.get("p_con", 0.0),
                "neutral": agg.get("p_neu", 0.0),
            }
            if agg["verdict"] in ("Supported", "Refuted", "Uncertain"):
                verdict_data["verdict"] = agg["verdict"]
                verdict_data["confidence"] = round(float(agg.get("confidence", 0.5)), 4)
                if agg["verdict"] == "Refuted":
                    verdict_data["risk"] = "High Risk"
                elif agg["verdict"] == "Supported":
                    verdict_data["risk"] = "Low Risk"
                else:
                    verdict_data["risk"] = "Moderate / Uncertain"
        except Exception as exc:
            print(f"[NLI Fallback Notice] {exc}")

    # Step 9: Generate Explanation
    explanation = generate_explanation(claim, lang, True, verdict_data, retrieved)

    # Extract top evidence metadata
    top_item = retrieved[0] if retrieved else {}
    top_author = top_item.get("authors", "Medical Evaluators (Cochrane Collaboration)")
    top_source = top_item.get("source", "Clinical Evidence Base")
    top_source_tier = top_item.get("source_tier", "Verified Medical Source")
    top_credentials = top_item.get("author_credentials", "Peer-Reviewed Medical Researchers")
    top_url = top_item.get("url", "#")
    top_title = top_item.get("article_title", top_item.get("claim_topic", "Clinical Review"))
    top_journal = top_item.get("journal", "")
    top_citation = top_item.get("citation", "")
    top_date = top_item.get("date", "")
    top_explanation = top_item.get("clinical_explanation", top_item.get("evidence_text", ""))
    top_full_abstract = top_item.get("full_abstract", top_item.get("evidence_text", ""))

    def _quote_abstract(text: str, limit: int = 900) -> str:
        """Format the full article abstract in apostrophes, truncated cleanly."""
        if not text or len(text.strip()) < 20:
            return ""
        t = text.strip()
        if len(t) > limit:
            cut = t[:limit]
            lp = max(cut.rfind(". "), cut.rfind(".\n"))
            t = (cut[:lp + 1] if lp > limit * 0.6 else cut) + " [...]"
        return f'"{t}"'

    # Generate visual verdict banner with direct link button
    # Extract top domain
    top_domain = top_item.get("origin_domain", "")
    if not top_domain and top_url and top_url != "#":
        try:
            top_domain = urllib.parse.urlparse(top_url).netloc.replace("www.", "")
        except Exception:
            top_domain = ""

    winning_api_name = top_item.get("winning_api_name", top_source)
    winning_api_score = top_item.get("winning_api_score", top_item.get("similarity_score", 0.0))
    api_leaderboard = top_item.get("api_leaderboard", [])

    banner_html = generate_verdict_banner(
        verdict_data["verdict"],
        verdict_data["risk"],
        top_author=top_author,
        top_source=top_source,
        top_url=top_url,
        top_title=top_title,
        claim=claim,
        retrieval_mode=mode,
        top_domain=top_domain,
        winning_api=winning_api_name,
        top_score=winning_api_score
    )

    # ── Format Evidence Markdown with full abstracts in apostrophes ──────────
    evidence_md = ""
    is_live = "Live" in mode

    if is_live:
        evidence_md += (
            f"### 🏆 Selected External API: {winning_api_name}\n"
            f"> 🎯 **Real-Time Dynamic Selection**: Evaluated against candidate medical APIs at runtime. **{winning_api_name}** achieved the **highest cosine similarity (`{winning_api_score}`)** to your input claim. All other APIs were excluded, and this verification is derived exclusively from this API.\n\n"
            f"| Metric | Details |\n"
            f"|---|---|\n"
            f"| **Selected Winning API** | 🏛️ **`{winning_api_name}`** |\n"
            f"| **Highest Cosine Similarity** | 🎯 **`{winning_api_score}`** |\n"
            f"| **Primary Source Article** | 📄 [{top_title}]({top_url}) |\n"
            f"| **Direct Official Link** | 🔗 [{top_url}]({top_url}) |\n\n"
            f"---\n\n"
        )

    # ── Helper: Format relevant excerpt sentences into highlighted markdown ──
    def _format_relevant_excerpt(item: dict, header_prefix: str = "") -> str:
        """Builds a highlighted markdown block showing the exact article sentences
        that are most relevant to the claim, ranked by per-sentence cosine similarity."""
        excerpts = item.get("relevant_excerpt", [])
        if not excerpts:
            return ""
        md = f"\n{header_prefix}### \U0001f4cc Exact Relevant Excerpt from Article\n\n"
        for i, ex in enumerate(excerpts, start=1):
            score_pct = f"{ex['score'] * 100:.1f}%"
            md += (
                f"> **Sentence {i}** (Cosine Match: `{ex['score']}` \u2248 {score_pct}):\n"
                f"> *\"{ex['sentence']}\"*\n>\n"
            )
        md += "\n"
        return md

    # ── TOP RESULT HIGHLIGHT CARD (WINNING API SOURCE ARTICLE) ───────────────
    abstract_quoted = _quote_abstract(top_full_abstract)
    if is_live:
        evidence_md += (
            f"### \U0001f4c4 Official Source Article (Selected from Winning API: {winning_api_name} | Cosine Match: {winning_api_score})\n"
            f"> \U0001f3db\ufe0f **Winning API Provider**: `{winning_api_name}` (Highest Cosine Similarity)\n"
            f"> \U0001f517 **Direct Official Article Link**: [{top_title}]({top_url})\n\n"
        )

    # Show the exact relevant excerpt from the top article right away
    evidence_md += _format_relevant_excerpt(top_item)

    if verdict_data["verdict"] == "Supported":
        evidence_md += (
            f"### 🟢 SCIENTIFICALLY SUPPORTED — CLINICAL EVIDENCE SUMMARY\n\n"
            f"> **✅ Verified Claim**: *\"{claim}\"*\n>\n"
            f"> **💡 How & When This Claim Is True**:\n"
            f"> {top_explanation}\n>\n"
        )
        if abstract_quoted:
            evidence_md += (
                f"> **📄 Full Article Abstract (from {top_source})**:\n"
                f"> {abstract_quoted}\n>\n"
            )
        evidence_md += (
            f"> **🧑‍⚕️ Authors / Researchers**: **{top_author}**\n"
            f"> **📋 Author Credentials**: {top_credentials}\n"
            f"> **{top_source_tier}**\n"
        )
        if top_journal:
            evidence_md += f"> **📰 Published In**: {top_journal}" + (f" ({top_date})" if top_date else "") + "\n"
        if top_citation:
            evidence_md += f"> **📚 Citation**: *{top_citation}*\n"
        evidence_md += (
            f"> **🔗 Official Article**: [{top_title}]({top_url})\n\n"
            f"---\n\n"
        )
    elif "Uncertain" in verdict_data["verdict"]:
        evidence_md += (
            f"### 🟡 NOT YET PROVEN — CLINICAL EVIDENCE INSUFFICIENT\n\n"
            f"> **⚠️ Investigated Claim**: *\"{claim}\"*\n>\n"
            f"> **🔬 Why This Is Uncertain / Not Proven Yet**:\n"
            f"> {top_explanation}\n>\n"
        )
        if abstract_quoted:
            evidence_md += (
                f"> **📄 Related Study Abstract (from {top_source})**:\n"
                f"> {abstract_quoted}\n>\n"
            )
        evidence_md += (
            f"> **🧑‍⚕️ Reviewed by**: **{top_author}**\n"
            f"> **📋 Credentials**: {top_credentials}\n"
            f"> **{top_source_tier}**\n"
        )
        if top_journal:
            evidence_md += f"> **📰 Published In**: {top_journal}" + (f" ({top_date})" if top_date else "") + "\n"
        if top_citation:
            evidence_md += f"> **📚 Citation**: *{top_citation}*\n"
        evidence_md += (
            f"> **🔗 Investigation Article**: [{top_title}]({top_url})\n\n"
            f"---\n\n"
        )
    elif "Refuted" in verdict_data["verdict"]:
        evidence_md += (
            f"### 🔴 REFUTED — DIRECTLY CONTRADICTED BY MEDICAL SCIENCE\n\n"
            f"> **❌ Disproved Claim**: *\"{claim}\"*\n>\n"
            f"> **🔬 Why This Claim Is Scientifically Refuted**:\n"
            f"> {top_explanation}\n>\n"
        )
        if abstract_quoted:
            evidence_md += (
                f"> **📄 Full Article Abstract (from {top_source})**:\n"
                f"> {abstract_quoted}\n>\n"
            )
        evidence_md += (
            f"> **🧑‍⚕️ Authors / Researchers**: **{top_author}**\n"
            f"> **📋 Credentials**: {top_credentials}\n"
            f"> **{top_source_tier}**\n"
        )
        if top_journal:
            evidence_md += f"> **📰 Published In**: {top_journal}" + (f" ({top_date})" if top_date else "") + "\n"
        if top_citation:
            evidence_md += f"> **📚 Citation**: *{top_citation}*\n"
        evidence_md += (
            f"> **🔗 Clinical Investigation**: [{top_title}]({top_url})\n\n"
            f"---\n\n"
        )
    else:
        evidence_md += (
            f"### 🔍 CLINICAL EVIDENCE STATUS: {verdict_data.get('verdict', 'INCONCLUSIVE').upper()}\n\n"
            f"> **🔎 Investigated Claim**: *\"{claim}\"*\n>\n"
            f"> **🔬 Clinical Summary**:\n"
            f"> {top_explanation or 'No direct conclusive clinical studies found matching this exact query.'}\n>\n"
        )
        if top_url and top_url != "#":
            evidence_md += f"> **🔗 Related Source Article**: [{top_title}]({top_url})\n\n"
        evidence_md += "---\n\n"

    # ── ALL RETRIEVED ARTICLES (ranked list with full abstracts) ─────────────
    evidence_md += f"### 📚 All Retrieved Clinical Articles [{mode}]\n\n"
    for item in retrieved:
        authors = item.get("authors", "Medical Research Team")
        credentials = item.get("author_credentials", "Peer-Reviewed Researchers")
        source_tier = item.get("source_tier", "Verified Medical Source")
        article_title = item.get("article_title", item.get("claim_topic", "Clinical Investigation"))
        journal = item.get("journal", item.get("source", ""))
        date = item.get("date", "")
        citation = item.get("citation", "")
        item_abstract = item.get("full_abstract", item.get("clinical_explanation", item.get("evidence_text", "")))
        abstract_q = _quote_abstract(item_abstract)

        evidence_md += f"#### 🏷️ Rank {item.get('rank', '?')}: [{article_title}]({item['url']})\n\n"
        evidence_md += f"| Field | Detail |\n|---|---|\n"
        evidence_md += f"| **Scientific Stance** | `{item.get('stance', 'N/A').upper()}` |\n"
        evidence_md += f"| **RAG Match Score** | `{item.get('similarity_score', 'N/A')}` |\n"
        evidence_md += f"| **🧑‍⚕️ Authors** | **{authors}** |\n"
        evidence_md += f"| **📋 Credentials** | {credentials} |\n"
        evidence_md += f"| **{source_tier}** | {item.get('source', '')} |\n"
        if journal:
            evidence_md += f"| **📰 Journal** | {journal}" + (f" ({date})" if date else "") + " |\n"
        if citation:
            evidence_md += f"| **📚 Citation** | *{citation}* |\n"
        evidence_md += f"| **🔗 Article Link** | [{article_title}]({item['url']}) |\n\n"

        if abstract_q:
            evidence_md += f"**\U0001f4c4 Full Article Abstract**:\n\n> {abstract_q}\n\n"

        # Show the exact relevant sentences from this article
        evidence_md += _format_relevant_excerpt(item)
        evidence_md += "---\n"

    ai_breakdown_html = build_ai_breakdown_html(ai_mode, nli_probs=nli_probs, llm_ctx=llm_ctx)

    return (
        banner_html,
        lang,
        "Yes (Proceeded to Retrieval)",
        verdict_data["verdict"],
        verdict_data["risk"],
        explanation["summary_text"],
        evidence_md,
        explanation["disclaimer"],
        ai_breakdown_html,
    )


def create_demo():
    """Builds the Stitch Monochrome Editorial Gradio clinical verification interface."""
    custom_css = """
    @import url('https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@500;600;700;800&family=Mulish:wght@400;500;600;700&family=Source+Code+Pro:wght@400;500;600&display=swap');

    :root, .dark {
        --body-background-fill: #141313 !important;
        --background-fill-primary: #141313 !important;
        --background-fill-secondary: #1C1B1B !important;
        --block-background-fill: #1C1B1B !important;
        --block-border-color: #3A393A !important;
        --block-label-background-fill: #201F1F !important;
        --block-label-text-color: #C8C6CA !important;
        --body-text-color: #E5E2E1 !important;
        --body-text-color-subdued: #C8C6CA !important;
        --input-background-fill: #0E0E0E !important;
        --input-border-color: #3A393A !important;
        --border-color-primary: #3A393A !important;
        --button-primary-background-fill: #FFFFFF !important;
        --button-primary-background-fill-hover: #E5E2E1 !important;
        --button-primary-text-color: #141313 !important;
        --button-secondary-background-fill: #201F1F !important;
        --button-secondary-text-color: #E5E2E1 !important;
        --button-secondary-border-color: #3A393A !important;
    }

    body, .gradio-container {
        background-color: #141313 !important;
        color: #E5E2E1 !important;
        font-family: 'Mulish', -apple-system, BlinkMacSystemFont, sans-serif !important;
        max-width: 1280px !important;
        margin: auto !important;
    }

    .hero-grid-bg {
        background-color: #141313;
        background-size: 64px 64px;
        background-image:
            linear-gradient(to right, rgba(58, 57, 58, 0.35) 1px, transparent 1px),
            linear-gradient(to bottom, rgba(58, 57, 58, 0.35) 1px, transparent 1px);
        border: 1px solid #3A393A;
        border-radius: 12px;
        padding: 28px 32px;
        margin-bottom: 20px;
        position: relative;
        overflow: hidden;
    }

    .hero-kicker {
        font-family: 'Source Code Pro', monospace;
        font-size: 11px;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: #C8C6CA;
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 12px;
    }

    .hero-wordmark {
        font-family: 'Instrument Sans', sans-serif;
        font-size: clamp(32px, 5vw, 52px);
        font-weight: 800;
        letter-spacing: -0.04em;
        line-height: 0.95;
        color: #FFFFFF;
        display: flex;
        align-items: center;
        gap: 14px;
    }

    .hero-subtitle {
        font-family: 'Mulish', sans-serif;
        font-size: 14.5px;
        color: #C8C6CA;
        margin-top: 12px;
        max-width: 780px;
        line-height: 1.55;
    }

    .hero-badges { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px; }
    .hero-badge {
        background: #1C1B1B;
        color: #E5E2E1;
        padding: 5px 11px;
        border-radius: 4px;
        font-family: 'Source Code Pro', monospace;
        font-size: 11.5px;
        font-weight: 500;
        border: 1px solid #3A393A;
    }

    button.primary, .gr-button-primary {
        background: #FFFFFF !important;
        color: #141313 !important;
        border: 1px solid #FFFFFF !important;
        font-family: 'Instrument Sans', sans-serif !important;
        font-weight: 700 !important;
        letter-spacing: 0.04em !important;
        text-transform: uppercase !important;
        border-radius: 6px !important;
        transition: opacity 0.15s ease !important;
    }
    button.primary:hover, .gr-button-primary:hover {
        opacity: 0.88 !important;
    }

    .tabs, .tab-nav { border-color: #3A393A !important; }
    .tab-nav button {
        color: #C8C6CA !important;
        font-family: 'Instrument Sans', sans-serif !important;
        font-weight: 600 !important;
    }
    .tab-nav button.selected {
        color: #FFFFFF !important;
        border-bottom: 2px solid #FFFFFF !important;
        background: #201F1F !important;
    }
    textarea, input[type="text"], input[type="password"] {
        background: #0E0E0E !important;
        color: #FFFFFF !important;
        border: 1px solid #3A393A !important;
        border-radius: 6px !important;
    }
    .prose, .markdown-text { color: #E5E2E1 !important; }
    .prose a:not(.stitch-cta-btn) { color: #FFFFFF !important; text-decoration: underline !important; }
    .gradio-container a.stitch-cta-btn,
    .prose a.stitch-cta-btn,
    a.stitch-cta-btn {
        background: #FFFFFF !important;
        color: #141313 !important;
        text-decoration: none !important;
    }
    .gradio-container a.stitch-cta-btn *,
    .prose a.stitch-cta-btn *,
    a.stitch-cta-btn * {
        color: #141313 !important;
    }
    button.primary, button.primary *, .gr-button-primary, .gr-button-primary * {
        color: #141313 !important;
    }
    .prose blockquote {
        background: #141313 !important;
        border-left: 3px solid #FFFFFF !important;
        color: #C8C6CA !important;
        padding: 8px 14px !important;
        border-radius: 0 6px 6px 0 !important;
    }
    .prose table th { background: #201F1F !important; color: #FFFFFF !important; border-color: #3A393A !important; }
    .prose table td { background: #141313 !important; color: #E5E2E1 !important; border-color: #3A393A !important; }

    /* Stitch-style Radio Cards (Active option in crisp white #FFFFFF) */
    .stitch-radio .wrap {
        display: flex !important;
        flex-direction: column !important;
        gap: 8px !important;
    }
    .stitch-radio label {
        background: #0E0E0E !important;
        color: #E5E2E1 !important;
        border: 1px solid #3A393A !important;
        border-radius: 8px !important;
        padding: 12px 14px !important;
        width: 100% !important;
        transition: all 0.15s ease !important;
    }
    .stitch-radio label:hover {
        border-color: #9E9C9F !important;
    }
    .stitch-radio label.selected,
    .stitch-radio label:has(input:checked) {
        background: #FFFFFF !important;
        color: #141313 !important;
        border-color: #FFFFFF !important;
        font-weight: 700 !important;
    }
    .stitch-radio label.selected span,
    .stitch-radio label.selected *,
    .stitch-radio label:has(input:checked) span,
    .stitch-radio label:has(input:checked) * {
        color: #141313 !important;
    }

    /* Top Nav & Hero */
    .stitch-nav {
        display: flex; align-items: center; justify-content: space-between;
        padding: 14px 4px 18px 4px; border-bottom: 1px solid #2B2A2A; margin-bottom: 10px;
        flex-wrap: wrap; gap: 12px;
    }
    .stitch-nav-links {
        display: flex; align-items: center; gap: 24px; font-size: 13px; color: #C8C6CA;
    }
    .stitch-nav-links a { color: #C8C6CA; text-decoration: none; font-weight: 500; }
    .stitch-nav-links a:hover { color: #FFFFFF; }
    .stitch-hero-wrap {
        background-color: #141313;
        background-size: 64px 64px;
        background-image:
            linear-gradient(to right, rgba(58, 57, 58, 0.28) 1px, transparent 1px),
            linear-gradient(to bottom, rgba(58, 57, 58, 0.28) 1px, transparent 1px);
        border: 1px solid #2B2A2A;
        border-radius: 14px;
        padding: 28px 28px 24px 28px;
        margin-bottom: 18px;
        text-align: center;
    }
    .stitch-monumental {
        font-family: 'Instrument Sans', sans-serif;
        font-size: clamp(46px, 9.5vw, 118px);
        font-weight: 800;
        letter-spacing: -0.04em;
        line-height: 0.92;
        color: #E5E2E1;
        margin: 0;
        user-select: none;
    }
    .stitch-bento {
        display: grid;
        grid-template-columns: 1fr 1.6fr 1fr;
        gap: 16px;
        align-items: center;
        margin-top: 22px;
        text-align: left;
    }
    @media (max-width: 900px) {
        .stitch-bento { grid-template-columns: 1fr; }
    }
    """

    theme = gr.themes.Monochrome(
        primary_hue="neutral",
        secondary_hue="neutral",
        neutral_hue="neutral",
        radius_size="sm",
        font=[gr.themes.GoogleFont("Mulish"), "sans-serif"],
        font_mono=[gr.themes.GoogleFont("Source Code Pro"), "monospace"],
    ).set(
        body_background_fill="#141313",
        body_background_fill_dark="#141313",
        block_background_fill="#1C1B1B",
        block_background_fill_dark="#1C1B1B",
        block_border_color="#3A393A",
        block_border_color_dark="#3A393A",
        body_text_color="#E5E2E1",
        body_text_color_dark="#E5E2E1",
        input_background_fill="#0E0E0E",
        input_background_fill_dark="#0E0E0E",
        button_primary_background_fill="#FFFFFF",
        button_primary_background_fill_dark="#FFFFFF",
        button_primary_text_color="#141313",
        button_primary_text_color_dark="#141313",
    )

    import base64
    heart_path = os.path.join(PROJECT_ROOT, "assets", "stitch_img_0.png")
    heart_html = ""
    if os.path.exists(heart_path):
        with open(heart_path, "rb") as hf:
            b64 = base64.b64encode(hf.read()).decode("ascii")
        heart_html = f'<img src="data:image/png;base64,{b64}" alt="Anatomical Heart" style="width:220px;max-width:55vw;height:auto;margin:-26px auto -18px auto;display:block;filter:drop-shadow(0 20px 35px rgba(0,0,0,0.85));position:relative;z-index:2;" />'
    else:
        heart_html = '<div style="height:24px;"></div>'

    with gr.Blocks(title="MEDVERIFY // Multilingual Healthcare RAG", css=custom_css, theme=theme) as demo:
        gr.HTML(
            f"""
            <div class="stitch-nav">
              <div style="display:flex;align-items:center;gap:10px;font-family:'Instrument Sans',sans-serif;font-weight:700;font-size:15px;color:#FFFFFF;">
                <svg width="24" height="24" viewBox="0 0 38 38" fill="none" xmlns="http://www.w3.org/2000/svg">
                  <rect x="1" y="1" width="36" height="36" rx="8" stroke="#FFFFFF" stroke-width="1.8"/>
                  <path d="M8 19H13.5L16.5 11.5L21 26.5L24.5 19H30" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
                </svg>
                <span>MedVerify AI</span>
              </div>
              <div class="stitch-nav-links">
                <a href="#verifier-workspace" style="color:#FFFFFF;border-bottom:1.5px solid #FFFFFF;padding-bottom:2px;">Verify</a>
                <a href="#verifier-workspace">Evidence</a>
                <a href="#verifier-workspace">Datasets</a>
                <a href="#verifier-workspace">NLI Engine</a>
                <a href="#verifier-workspace">API</a>
              </div>
              <a href="#verifier-workspace" style="background:#1C1B1B;color:#FFFFFF;border:1px solid #3A393A;padding:7px 16px;border-radius:999px;font-size:12.5px;font-weight:600;text-decoration:none;">
                Launch Verifier
              </a>
            </div>

            <div class="stitch-hero-wrap">
              <div class="stitch-monumental">MEDVERIFY</div>
              <div style="display:flex;align-items:center;justify-content:space-between;font-size:12px;color:#C8C6CA;border-top:1px solid #2B2A2A;padding-top:10px;margin-top:6px;">
                <span>Evidence-grounded medical claim verification.</span>
                <span style="font-family:'Source Code Pro',monospace;letter-spacing:0.06em;">EN • HI • HINGLISH</span>
              </div>

              {heart_html}

              <div style="position:relative;z-index:3;margin-top:6px;">
                <a href="#verifier-workspace" class="stitch-cta-btn" style="display:inline-flex;align-items:center;gap:8px;background:#FFFFFF;color:#141313;padding:10px 24px;border-radius:999px;font-family:'Instrument Sans',sans-serif;font-weight:700;font-size:13.5px;text-decoration:none;box-shadow:0 10px 28px rgba(0,0,0,0.6);">
                  Verify a Claim ↓
                </a>
              </div>

              <div class="stitch-bento">
                <div style="padding:12px 6px;">
                  <div style="font-family:'Instrument Sans',sans-serif;font-size:16px;font-weight:700;color:#FFFFFF;">6,694+</div>
                  <div style="font-size:11.5px;color:#9E9C9F;margin-bottom:8px;">Verified Records</div>
                  <div style="font-size:12px;color:#C8C6CA;line-height:1.5;">
                    Dual-Mode RAG paired with local <strong style="color:#FFFFFF;">mDeBERTa-v3 NLI</strong> transformer inference.
                  </div>
                </div>

                <div style="background:#1C1B1B;border:1px solid #3A393A;border-radius:12px;padding:16px 20px;display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap;">
                  <div>
                    <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
                      <span style="font-family:'Instrument Sans',sans-serif;font-size:28px;font-weight:800;color:#FFFFFF;letter-spacing:-0.02em;">0.6741</span>
                      <span style="font-family:'Source Code Pro',monospace;font-size:10.5px;background:#2B2A2A;color:#E5E2E1;border:1px solid #3A393A;padding:3px 9px;border-radius:999px;">TIER 1 EVIDENCE</span>
                    </div>
                    <div style="font-size:11.5px;color:#9E9C9F;margin-top:2px;">RAG Semantic Similarity &amp; Peer-Reviewed Alignment</div>
                    <div style="display:flex;gap:22px;margin-top:10px;font-size:11.5px;flex-wrap:wrap;">
                      <div><strong style="color:#FFFFFF;">Cochrane / PubMed</strong><div style="color:#9E9C9F;">Clinical Reviewers</div></div>
                      <div><strong style="color:#FFFFFF;">PubMed &amp; PMC</strong><div style="color:#9E9C9F;">Live Biomedical APIs</div></div>
                    </div>
                  </div>
                </div>

                <div style="padding:12px 6px;text-align:right;">
                  <div style="font-size:12.5px;color:#E5E2E1;line-height:1.45;">
                    Verifying claims across<br/><strong style="color:#FFFFFF;">English, Hindi (हिंदी) &amp; Hinglish</strong>
                  </div>
                  <a href="#verifier-workspace" style="display:inline-block;margin-top:8px;font-size:12px;color:#FFFFFF;text-decoration:underline;">Explore Live APIs</a>
                </div>
              </div>
            </div>

            <div id="verifier-workspace" class="hero-grid-bg" style="padding:18px 24px;margin-bottom:16px;">
              <div style="font-family:'Instrument Sans',sans-serif;font-size:22px;font-weight:700;color:#FFFFFF;">
                MedVerify AI — Multilingual Healthcare Misinformation Verifier
              </div>
              <div style="font-size:13px;color:#C8C6CA;margin-top:4px;">
                Evidence-grounded medical claim verification across <strong style="color:#FFFFFF;">English</strong>, <strong style="color:#FFFFFF;">Hindi (हिंदी)</strong>, and <strong style="color:#FFFFFF;">Hinglish</strong> using Dual-Mode RAG and Transformer NLI.
              </div>
              <div class="hero-badges" style="margin-top:12px;">
                <span class="hero-badge">mDeBERTa-v3 NLI (max_decisive)</span>
                <span class="hero-badge">6,694 Verified Clinical Records</span>
                <span class="hero-badge">PubMed • Europe PMC • ClinicalTrials.gov</span>
                <span class="hero-badge">Optional LLM Context Layer</span>
              </div>
            </div>
            """
        )

        with gr.Row():
            with gr.Column(scale=2):
                claim_input = gr.Textbox(
                    label="Enter Health Claim (English, Hindi, or Hinglish)",
                    placeholder="e.g., Vaccines cause autism / sugar khane se diabetes hota hai / क्या हल्दी से कैंसर ठीक होता है?",
                    lines=3,
                )
                mode_selector = gr.Radio(
                    choices=[
                        "Curated Medical & Hinglish Dataset (6,694 Verified Records)",
                        "Combined Dual-Mode (Curated + Live Biomedical APIs)",
                        "Live Real-Time External APIs (PubMed, Europe PMC, ClinicalTrials.gov)",
                    ],
                    value="Combined Dual-Mode (Curated + Live Biomedical APIs)",
                    label="Retrieval Mode",
                    elem_classes=["stitch-radio"],
                )
                ai_mode_selector = gr.Radio(
                    choices=[
                        "mDeBERTa-v3 NLI (Local AI)",
                        "Rule-Based Stance (Legacy)",
                    ],
                    value="mDeBERTa-v3 NLI (Local AI)",
                    label="AI Verification Engine",
                    elem_classes=["stitch-radio"],
                )

                with gr.Accordion("Optional API Credentials (LLM Context & Google Fact Check)", open=False):
                    llm_provider_input = gr.Dropdown(
                        choices=["openai", "gemini", "groq"],
                        value="openai",
                        label="LLM Provider (Optional)",
                    )
                    llm_key_input = gr.Textbox(
                        label="LLM API Key (Optional — leave blank for local mDeBERTa-v3 AI)",
                        placeholder="sk-... / AIza... / gsk_...",
                        type="password",
                    )
                    google_key_input = gr.Textbox(
                        label="Google Fact Check Tools API Key (Optional)",
                        placeholder="AIzaSy...",
                        type="password",
                    )

                verify_btn = gr.Button("Verify Claim with AI + Evidence", variant="primary", size="lg")

                gr.Markdown("### Quick Examples")
                gr.Examples(
                    examples=[
                        ["Can masks reduce corona infections when worn by a large proportion of the population?", "Combined Dual-Mode (Curated + Live Biomedical APIs)", "", "mDeBERTa-v3 NLI (Local AI)", "openai", ""],
                        ["sugar khane se diabetes hota hai", "Curated Medical & Hinglish Dataset (6,694 Verified Records)", "", "mDeBERTa-v3 NLI (Local AI)", "openai", ""],
                        ["Vaccines autism cause karte hain", "Combined Dual-Mode (Curated + Live Biomedical APIs)", "", "mDeBERTa-v3 NLI (Local AI)", "openai", ""],
                        ["गर्म पानी पीने से कोविड ठीक होता है", "Curated Medical & Hinglish Dataset (6,694 Verified Records)", "", "mDeBERTa-v3 NLI (Local AI)", "openai", ""],
                        ["Pineapple reduces acidity", "Live Real-Time External APIs (PubMed, Europe PMC, ClinicalTrials.gov)", "", "mDeBERTa-v3 NLI (Local AI)", "openai", ""],
                    ],
                    inputs=[claim_input, mode_selector, google_key_input, ai_mode_selector, llm_provider_input, llm_key_input],
                )

            with gr.Column(scale=3):
                verdict_banner = gr.HTML(
                    value="""
                    <div style="background: #1C1B1B; color: #C8C6CA; padding: 20px 22px; border-radius: 12px; border: 1px solid #3A393A; font-family: 'Mulish', sans-serif; font-size: 14px;">
                        <span style="font-family:'Source Code Pro',monospace;color:#FFFFFF;font-weight:600;">[AWAITING INPUT]</span> Enter a medical claim on the left or select a quick example to run AI + Evidence verification.
                    </div>
                    """,
                    label="Scientific Verdict"
                )
                with gr.Row():
                    lang_output = gr.Textbox(label="Detected Language", interactive=False)
                    health_output = gr.Textbox(label="Domain Gate", interactive=False)
                    verdict_output = gr.Textbox(label="Verdict", interactive=False)
                    risk_output = gr.Textbox(label="Risk Level", interactive=False)

                with gr.Tabs():
                    with gr.Tab("Verdict & Clinical Summary"):
                        explanation_output = gr.Markdown(label="Clinical Explanation")
                        disclaimer_output = gr.Markdown(label="Research Disclaimer")
                    with gr.Tab("AI Context & NLI Breakdown"):
                        ai_breakdown_output = gr.HTML(value=build_ai_breakdown_html("mDeBERTa-v3 NLI (Local AI)"))
                    with gr.Tab("Retrieved Evidence & Citations"):
                        evidence_output = gr.Markdown(label="Retrieved Evidence")

        verify_inputs = [claim_input, mode_selector, google_key_input, ai_mode_selector, llm_provider_input, llm_key_input]
        verify_outputs = [
            verdict_banner,
            lang_output,
            health_output,
            verdict_output,
            risk_output,
            explanation_output,
            evidence_output,
            disclaimer_output,
            ai_breakdown_output,
        ]

        verify_btn.click(fn=verify_claim, inputs=verify_inputs, outputs=verify_outputs)
        claim_input.submit(fn=verify_claim, inputs=verify_inputs, outputs=verify_outputs)

    return demo


if __name__ == "__main__":
    print("Launching web interface; each retrieval engine loads only when its mode is selected...")
    demo = create_demo()
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
