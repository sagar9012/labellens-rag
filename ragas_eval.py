"""Ragas evaluation of the RAG chatbot on a small hand-written test set (eval_questions.json).

Metrics (all scored 0 to 1, higher is better):
  faithfulness       - is every claim in the answer supported by the retrieved excerpts? (catches hallucination)
  answer_relevancy   - does the answer actually address the question?
  context_precision  - are the useful excerpts ranked near the top of what was retrieved?
  context_recall     - did retrieval find all the facts needed for the reference answer?

Run from the command line:   GROQ_API_KEY=... python ragas_eval.py
or press "Run evaluation" in the app's Evaluation tab."""
import json, os, time
from pathlib import Path

import pandas as pd

import rag

HERE = Path(__file__).parent
RESULTS_FILE = HERE / "eval_results.csv"
METRIC_COLS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


def load_questions():
    return json.loads((HERE / "eval_questions.json").read_text())


def run_eval(chat_llm, judge_llm, retriever, labels, embeddings, k=5, progress=None,
             chat_name="", judge_name="", workers=2, timeout=240):
    from ragas import EvaluationDataset, RunConfig, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy

    # 1) run our own RAG pipeline on every test question
    rows = []
    qs = load_questions()
    for i, item in enumerate(qs):
        q = item["question"]
        docs = retriever.invoke(q, k=k, drugs=rag.detect_drugs(q, labels))
        rows.append({"user_input": q, "retrieved_contexts": [d.page_content for d in docs],
                     "response": rag.answer(chat_llm, docs, q), "reference": item["reference"]})
        if progress:
            progress((i + 1) / (2 * len(qs)), f"Answered {i + 1}/{len(qs)} test questions")

    # 2) let Ragas score them, using an LLM as the judge
    if progress:
        progress(0.5, "Ragas is scoring the answers (LLM-as-a-judge)...")
    judge = LangchainLLMWrapper(judge_llm)
    from langchain_core.embeddings import Embeddings

    class NamedEmbeddings(Embeddings):   # thin adapter: Ragas expects `.model` to be a plain string
        model = rag.EMBED_MODEL
        def embed_documents(self, texts): return embeddings.embed_documents(texts)
        def embed_query(self, text): return embeddings.embed_query(text)

    result = evaluate(
        EvaluationDataset.from_list(rows),
        metrics=[Faithfulness(), ResponseRelevancy(strictness=1), LLMContextPrecisionWithReference(), LLMContextRecall()],
        llm=judge, embeddings=LangchainEmbeddingsWrapper(NamedEmbeddings()),
        run_config=RunConfig(max_workers=workers, timeout=timeout, max_retries=8, max_wait=60),
        show_progress=False,
    )
    df = result.to_pandas()
    df = df.rename(columns={"llm_context_precision_with_reference": "context_precision"})
    df = df[["user_input", "response", "reference"] + [c for c in METRIC_COLS if c in df.columns]]
    df["chat_model"], df["judge_model"] = chat_name, judge_name
    df["run_at"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    df.to_csv(RESULTS_FILE, index=False)
    if progress:
        progress(1.0, "Done")
    return df


if __name__ == "__main__":
    key = os.environ["GROQ_API_KEY"]
    emb = rag.get_embeddings()
    retriever = rag.HybridRetriever(rag.load_index(emb))
    chat = os.environ.get("CHAT_MODEL", "llama-3.3-70b-versatile")
    judge = os.environ.get("JUDGE_MODEL", "llama-3.3-70b-versatile")
    out = run_eval(rag.get_llm(key, model=chat), rag.get_llm(key, model=judge),
                   retriever, rag.load_labels(), emb, chat_name=chat, judge_name=judge)
    print(out[METRIC_COLS].mean().round(3))
