"""Streamlit demo UI.   Run:  streamlit run frontend/streamlit_app.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app.workflow.graph import build_variant  # noqa: E402

st.set_page_config(page_title="Hallucination Detection & Correction", page_icon="🔍", layout="wide")

STATUS_COLOR = {"SUPPORTED": "#1a7f37", "UNSUPPORTED": "#9a6700", "CONTRADICTED": "#cf222e"}
SAMPLES = [
    "Tell me about Albert Einstein",
    "Who discovered penicillin?",
    "Tell me about Marie Curie",
    "Tell me about the Eiffel Tower",
    "Why is Python called Python?",
    "Tell me about Apollo 11",
    "Tell me about Mount Everest",
]


@st.cache_resource(show_spinner="Loading pipeline (models, index)...")
def load_pipeline(variant: str):
    return build_variant(variant)


def badge(status: str) -> str:
    return f"<span style='background:{STATUS_COLOR.get(status, '#555')};color:white;padding:2px 8px;border-radius:10px;font-size:0.8em'>{status}</span>"


def highlight(response: str, analyses) -> str:
    """Colour each source sentence of the original response by the worst status among its claims."""
    rank = {"SUPPORTED": 0, "UNSUPPORTED": 1, "CONTRADICTED": 2}
    worst = {}
    for a in analyses:
        s = a["source_sentence"]
        if s and rank[a["status"]] >= rank.get(worst.get(s, "SUPPORTED"), 0):
            worst[s] = a["status"]
    html = response
    for sent, status in worst.items():
        html = html.replace(sent, f"<mark style='background:{STATUS_COLOR[status]}22;border-bottom:2px solid {STATUS_COLOR[status]}'>{sent}</mark>")
    return html


# ------------------------------------------------------------------------------------------ sidebar
st.sidebar.title("Settings")
variant = st.sidebar.selectbox("Pipeline", ["proposed", "baseline", "no_claim_extraction", "no_lora_detector", "no_verification", "no_confidence", "no_rag"], help="'proposed' is the full system; the others are the baseline and ablations.")
pipe = load_pipeline(variant)
top_k = st.sidebar.slider("Evidence chunks per claim (top-k)", 1, 10, pipe.options.top_k)
pipe.options.top_k = top_k
st.sidebar.markdown("**Active components**")
st.sidebar.write(
    {
        "LLM": pipe.llm.name,
        "Detector": pipe.detector.name,
        "Verifier": pipe.verifier.name,
        "Embedder": getattr(pipe.retriever, "embedder_name", "none"),
        "LangGraph": pipe.graph is not None,
        "Demo mode": pipe.settings.demo_mode,
    }
)
for w in pipe.init_warnings:
    st.sidebar.warning(w)
st.sidebar.caption("Set LLM_PROVIDER / OLLAMA_MODEL in .env, then restart, to use a real model.")

# ------------------------------------------------------------------------------------------ main
st.title("🔍 Evidence-Grounded Hallucination Detection & Correction")
st.caption("Query → LLM → claims → detection → retrieval (FAISS) → verification → correction → confidence")

col_q, col_s = st.columns([3, 1])
with col_s:
    sample = st.selectbox("Sample questions", [""] + SAMPLES)
with col_q:
    query = st.text_input("Ask a question", value=sample, placeholder="e.g. Who discovered penicillin?")
own = st.checkbox("Analyse my own answer instead of generating one")
given = st.text_area("Answer to analyse", height=100, placeholder="Paste an answer here...") if own else None

if st.button("Run pipeline", type="primary", disabled=not query.strip() or (own and not (given or "").strip())):
    with st.spinner("Running pipeline..."):
        st.session_state["result"] = pipe.run(query.strip(), response=(given or None) if own else None)

res = st.session_state.get("result")
if res:
    for w in res["warnings"]:
        st.warning(w)
    analyses = res["hallucination_analysis"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Evidence support score", f"{res['overall_confidence']:.0%}")
    c2.metric("Claims", len(analyses))
    c3.metric("Flagged (unsupported/contradicted)", sum(a["status"] != "SUPPORTED" for a in analyses))
    c4.metric("Evidence chunks", len(res["evidence"]))

    tabs = st.tabs(["Original response", "Claim analysis", "Evidence", "Corrected response", "Confidence", "Comparison"])

    with tabs[0]:
        st.markdown(highlight(res["original_response"], analyses) or "_(empty response)_", unsafe_allow_html=True)
        st.caption("Highlighted by the worst claim status in each sentence.")

    with tabs[1]:
        if not analyses:
            st.info("No factual claims were extracted.")
        for a in analyses:
            with st.expander(f"{a['claim_id']} · {a['claim']}", expanded=a["status"] != "SUPPORTED"):
                st.markdown(f"{badge(a['status'])} &nbsp; confidence **{a['confidence']:.2f}** &nbsp; detector: `{a['detector_label']}` &nbsp; verifier: `{a['verdict']}`", unsafe_allow_html=True)
                if a["rationale"]:
                    st.caption(a["rationale"])
                for e in a["evidence"]:
                    st.markdown(f"> {e['text']}\n\n`{e['evidence_id']}` · {e['source']} · page {e['page']} · score {e['score']:.3f}")
                if not a["evidence"]:
                    st.write("_No evidence attached._")

    with tabs[2]:
        if res["evidence"]:
            df = pd.DataFrame([{"evidence_id": e["evidence_id"], "document": e["document"], "source": e["source"], "page": e["page"], "chunk": e["chunk_id"], "score": e["score"], "used by claims": ", ".join(e["claim_ids"]), "text": e["text"]} for e in res["evidence"]])
            st.dataframe(df, hide_index=True)
        else:
            st.info("No evidence retrieved (empty knowledge base or RAG disabled).")

    with tabs[3]:
        st.success(res["corrected_response"] or "_(empty)_")
        if res["corrections"]:
            st.markdown("**Edits**")
            st.dataframe(pd.DataFrame(res["corrections"]), hide_index=True)

    with tabs[4]:
        if analyses:
            df = pd.DataFrame({"claim": [a["claim_id"] for a in analyses], "confidence": [a["confidence"] for a in analyses]}).set_index("claim")
            st.bar_chart(df)
            sig = pd.DataFrame([{"claim": a["claim_id"], **a["signals"]} for a in analyses]).set_index("claim")
            st.markdown("**Signals behind each claim confidence** (detector, retrieval, verification, agreement)")
            st.dataframe(sig.round(3))
        st.caption("Claim confidence = estimated probability the ORIGINAL claim is supported. Overall = confidence in the grounded response.")

    with tabs[5]:
        left, right = st.columns(2)
        with left:
            st.subheader("Original answer")
            st.markdown(highlight(res["original_response"], analyses), unsafe_allow_html=True)
        with right:
            st.subheader("Corrected, grounded answer")
            st.success(res["corrected_response"])
        st.json(res["backends"], expanded=False)
        with st.expander("Raw JSON result"):
            st.json(res)
