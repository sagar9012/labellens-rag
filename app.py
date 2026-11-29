"""LabelLens - ask questions about FDA drug labels (RAG chatbot with citations + Ragas evaluation)."""
import os

import pandas as pd
import streamlit as st

import ragas_eval as ev
import rag

st.set_page_config(page_title="LabelLens - FDA Drug Label Q&A", page_icon="💊", layout="wide")

# Groq retires models from time to time, so the real list is fetched live with your key.
# These are only used to order that list (first one found = default) or as a fallback.
PREFERRED_MODELS = ["llama-3.3-70b-versatile", "openai/gpt-oss-120b", "openai/gpt-oss-20b",
                    "meta-llama/llama-4-scout-17b-16e-instruct", "qwen/qwen3-32b", "llama-3.1-8b-instant"]
NOT_CHAT = ("whisper", "tts", "guard", "embed", "orpheus", "playai", "compound", "allam", "safeguard")
EXAMPLES = [
    "What is the boxed warning for Xarelto?",
    "What is the recommended dose of Eliquis for atrial fibrillation?",
    "Who should not take Ozempic?",
    "How should Lantus be stored?",
    "What are the most common side effects of Jardiance?",
    "Can Zoloft be used during pregnancy?",
]


# ---------- cached resources (loaded once per server, not on every click) ----------
@st.cache_resource(show_spinner="Loading the embedding model and vector index...")
def load_resources():
    emb = rag.get_embeddings()
    store = rag.load_index(emb)
    return emb, rag.HybridRetriever(store), rag.load_labels()


def secret_key():
    """Read the Groq key from Streamlit secrets. Accepts GROQ_API_KEY at the top level or inside a
    [section], and strips stray spaces/quotes that often sneak in when pasting."""
    try:
        found = st.secrets.get("GROQ_API_KEY") or st.secrets.get("groq_api_key")
        if not found:
            for v in st.secrets.values():
                if hasattr(v, "get") and v.get("GROQ_API_KEY"):
                    found = v.get("GROQ_API_KEY")
    except Exception:          # no secrets set at all
        found = None
    return str(found or os.environ.get("GROQ_API_KEY", "")).strip().strip('"').strip("'")


def save_typed_key():
    # Copy the box into a plain session value. (Widget values are deleted by Streamlit when the
    # widget is not drawn on a rerun, so we never read the key from the widget itself.)
    st.session_state.groq_key = st.session_state.get("key_box", "").strip().strip('"').strip("'")
    st.session_state.pop("key_status", None)


def check_key(key):
    """Ask Groq once whether the key works and which models it can use; remember it for this session."""
    if st.session_state.get("key_status", (None,))[0] != key:
        try:
            from groq import Groq
            models = Groq(api_key=key).models.list().data
            ids = [m.id for m in models if getattr(m, "active", True) and not any(w in m.id.lower() for w in NOT_CHAT)]
            st.session_state.key_status = (key, "ok")
            st.session_state.groq_models = ids
        except Exception as e:
            msg = "invalid" if "401" in str(e) or "invalid" in str(e).lower() else f"error: {e}"
            st.session_state.key_status = (key, msg)
    return st.session_state.key_status[1]


def chat_models():
    live = st.session_state.get("groq_models") or []
    ordered = [m for m in PREFERRED_MODELS if m in live] + sorted(m for m in live if m not in PREFERRED_MODELS)
    return ordered or PREFERRED_MODELS


emb, retriever, labels = load_resources()
drug_names = [l["drug"] for l in labels]

# ---------- sidebar ----------
with st.sidebar:
    st.title("💊 LabelLens")
    st.caption("RAG chatbot over official FDA drug labels")
    api_key = secret_key()
    if not api_key:
        st.text_input("Groq API key (starts with gsk_)", type="password", key="key_box",
                      on_change=save_typed_key, help="Paste it and press Enter. Better: add it in the app's Secrets.")
        api_key = st.session_state.get("groq_key", "")
    if api_key:
        status = check_key(api_key)
        if status == "ok":
            st.success("Groq API key works", icon="🔑")
        elif status == "invalid":
            st.error("Groq rejected this key. Create a new one at console.groq.com and paste it again.")
            api_key = ""
        else:
            st.warning(f"Could not check the key ({status[:120]}). Will still try it.")
    else:
        st.info("Add your free Groq API key to start asking questions.")
    model = st.selectbox("LLM (free on Groq, live list)", chat_models())
    uploaded = [n.removesuffix(".pdf") for n in st.session_state.get("added_pdfs", [])]
    scope = st.selectbox("Search in", ["Auto-detect drug from question", "All labels"] + uploaded + drug_names)
    k = st.slider("Excerpts to retrieve (k)", 3, 10, 5)

    st.divider()
    st.subheader("Add your own label PDF")
    pdf = st.file_uploader("e.g. a DailyMed PDF", type="pdf")
    if pdf and pdf.name not in st.session_state.setdefault("added_pdfs", []):
        with st.spinner(f"Indexing {pdf.name}..."):
            docs = rag.pdf_to_docs(pdf, pdf.name.removesuffix(".pdf"))
            retriever.add_documents(docs)
        st.session_state.added_pdfs.append(pdf.name)
        st.rerun()
    for name in st.session_state.get("added_pdfs", []):
        st.caption(f"✅ {name} added (pick it under 'Search in' or ask with 'All labels')")
    st.divider()
    st.caption("For information only. Not medical advice. Always read the full label.")


def scope_drugs(question):
    if scope == "All labels":
        return None
    if scope.startswith("Auto-detect"):
        return rag.detect_drugs(question, labels) or None
    return [scope]


tab_chat, tab_eval, tab_data, tab_how = st.tabs(["💬 Ask the labels", "📊 Evaluation (Ragas)", "📚 Labels in the index", "⚙️ How it works"])

# ---------- chat ----------
with tab_chat:
    st.header("Ask a question about a drug label")
    st.caption(f"{len(labels)} FDA prescribing labels · {len(retriever.docs):,} searchable chunks · every answer cites its sources")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    cols = st.columns(3)
    clicked = None
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 3].button(ex, use_container_width=True, key=f"ex{i}"):
            clicked = ex

    def show_sources(sources):
        with st.expander(f"📎 Sources ({len(sources)} label excerpts)"):
            for i, s in enumerate(sources, start=1):
                link = f" · [open label]({s['source']})" if s["source"].startswith("http") else ""
                st.markdown(f"**[{i}] {s['drug']} — {s['section']}**{link}")
                st.caption(s["text"][:700] + ("…" if len(s["text"]) > 700 else ""))

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"], unsafe_allow_html=True)
            if m.get("sources"):
                show_sources(m["sources"])

    question = st.chat_input("e.g. What are the contraindications for Entresto?") or clicked
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        if not api_key:
            reply, sources = ("⚠️ No working Groq API key yet. Paste it in the sidebar box and press **Enter**, "
                              "or add `GROQ_API_KEY = \"gsk_...\"` in the app's Settings → Secrets."), []
        else:
            drugs = scope_drugs(question)
            with st.spinner("Searching the labels and writing the answer..."):
                docs = retriever.invoke(question, k=k, drugs=drugs)
                try:
                    reply = rag.answer(rag.get_llm(api_key, model), docs, question)
                except Exception as e:
                    reply = f"⚠️ The LLM call failed: {e}"
            if drugs:
                reply += "\n\n<sub>Searched only: " + ", ".join(drugs) + "</sub>"
            sources = [{"drug": d.metadata["drug"], "section": d.metadata["section"], "source": d.metadata["source"],
                        "text": d.page_content.split("\n", 1)[-1]} for d in docs]
        st.session_state.messages.append({"role": "assistant", "content": reply, "sources": sources})
        st.rerun()

# ---------- evaluation ----------
with tab_eval:
    st.header("How good are the answers? (Ragas evaluation)")
    st.markdown(
        "We run the chatbot on **10 test questions** with hand-written reference answers taken from the labels, "
        "then [Ragas](https://docs.ragas.io) uses an LLM as a judge to score each answer from 0 to 1.")
    m1, m2, m3, m4 = st.columns(4)
    m1.markdown("**Faithfulness**  \nIs the answer backed by the retrieved text? (no hallucination)")
    m2.markdown("**Answer relevancy**  \nDoes it actually answer the question?")
    m3.markdown("**Context precision**  \nAre the useful excerpts ranked at the top?")
    m4.markdown("**Context recall**  \nDid search find all the facts needed?")

    if ev.RESULTS_FILE.exists():
        df = pd.read_csv(ev.RESULTS_FILE)
        cols = [c for c in ev.METRIC_COLS if c in df.columns]
        if "judge_model" in df.columns:
            st.caption(f"Last run: {df['run_at'].iloc[0]} · answers by `{df['chat_model'].iloc[0]}` · "
                       f"judged by `{df['judge_model'].iloc[0]}`")
            if "local test" in str(df["judge_model"].iloc[0]):
                st.info("These scores come from a local test run with a small 3B model as the judge (blank cells = "
                        "the judge's output could not be parsed). Press **Run Ragas evaluation now** below to "
                        "re-score with Llama 3.3 70B on Groq.")
        st.subheader("Average scores")
        for col, c in zip(st.columns(len(cols)), cols):
            col.metric(c.replace("_", " ").title(), f"{df[c].mean():.2f}")
        st.bar_chart(df[cols].mean().rename("score"), horizontal=True)
        st.subheader("Per question")
        show = df.drop(columns=[c for c in ["chat_model", "judge_model", "run_at"] if c in df.columns])
        st.dataframe(show.style.format({c: "{:.2f}" for c in cols}), use_container_width=True, hide_index=True)
        st.download_button("Download results CSV", df.to_csv(index=False), "eval_results.csv")
    else:
        st.info("No evaluation results yet. Press the button below to run one (takes about 3 to 6 minutes on the free Groq tier).")

    judge = st.selectbox("Judge LLM", chat_models())
    if st.button("▶️ Run Ragas evaluation now", disabled=not api_key, type="primary"):
        bar = st.progress(0.0, "Starting...")
        try:
            ev.run_eval(rag.get_llm(api_key, model), rag.get_llm(api_key, judge), retriever, labels, emb, k=k,
                        progress=lambda p, msg: bar.progress(p, msg), chat_name=model, judge_name=judge)
            st.success("Evaluation finished. Tip: download the CSV and upload it to your GitHub repo as "
                       "eval_results.csv so the scores stay after the app restarts.")
            st.rerun()
        except Exception as e:
            st.error(f"Evaluation failed: {e}")

# ---------- data ----------
with tab_data:
    st.header("Drug labels in the knowledge base")
    st.caption("Downloaded from the free openFDA drug label API (the same Structured Product Labels shown on DailyMed).")
    rows = [{"Brand": l["drug"], "Generic name": l["generic_name"], "Manufacturer": l["manufacturer"],
             "Label version": l["effective_time"], "Sections": len(l["sections"]),
             "Chunks": sum(d.metadata["drug"] == l["drug"] for d in retriever.docs), "DailyMed": l["url"]}
            for l in labels]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True,
                 column_config={"DailyMed": st.column_config.LinkColumn(display_text="open")})

# ---------- how it works ----------
with tab_how:
    st.header("How LabelLens works")
    st.markdown("""
1. **Data**: 14 FDA prescribing labels pulled from the openFDA API, split by label section
   (Boxed Warning, Dosage, Contraindications, ...).
2. **Chunking**: each section is cut into ~1,200 character chunks with 150 characters of overlap.
   The drug and section name are added to the top of every chunk so search knows what each piece is about.
3. **Embeddings**: `all-MiniLM-L6-v2` (free sentence-transformers model, run on CPU with ONNX via fastembed).
4. **Vector database**: FAISS. The index is **built ahead of time** (`build_index.py`) and shipped with the app,
   so the app starts fast.
5. **Hybrid retrieval**: FAISS (meaning) + BM25 (exact words like doses and drug names) + a section hint
   (e.g. "boxed warning" → Boxed Warning section), merged with Reciprocal Rank Fusion. If the question names a
   drug, only that drug's label is searched, so answers never mix up drugs.
6. **Generation**: a free Llama 3 model on Groq, told to answer **only** from the excerpts and cite them like [1].
7. **Evaluation**: Ragas scores faithfulness, answer relevancy, context precision and context recall.
""")
