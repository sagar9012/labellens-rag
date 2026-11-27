# 💊 LabelLens: RAG chatbot for FDA drug labels

Ask plain-English questions about official FDA prescribing labels (Keytruda, Ozempic, Eliquis, Humira and 10 more)
and get short answers **with citations** to the exact label section. Includes a **Ragas** evaluation tab.

**Stack:** LangChain · FAISS · sentence-transformers `all-MiniLM-L6-v2` (ONNX, via fastembed) · BM25 hybrid search ·
Llama 3 on Groq (free tier) · Ragas · Streamlit

## How it works
1. `fetch_labels.py` downloads 14 prescribing labels from the free openFDA API into `labels.json` (one entry per drug, text split by label section).
2. `build_index.py` cuts every section into ~1,200-character chunks (150 overlap), adds a "Drug: X. Section: Y." header to each chunk, embeds them and saves a FAISS index (`faiss_index.faiss` + `faiss_index.pkl`). The index is precomputed, so the app starts quickly.
3. `rag.py` does **hybrid retrieval**: FAISS similarity + BM25 keyword search + a section hint (e.g. "boxed warning" → Boxed Warning), merged with Reciprocal Rank Fusion. If the question names a drug, only that drug's label is searched.
4. The LLM is told to answer only from the retrieved excerpts and cite them like [1], or to say it could not find the answer.
5. `ragas_eval.py` runs 10 test questions (`eval_questions.json`, reference answers written from the labels) and scores **faithfulness, answer relevancy, context precision, context recall**. Results are saved to `eval_results.csv` and shown in the app.

## Files (all in one folder, no subfolders)
| File | What it is |
|---|---|
| `app.py` | Streamlit app (chat, evaluation, data, how-it-works tabs) |
| `rag.py` | Chunking, embeddings, FAISS, hybrid retriever, prompt, LLM |
| `ragas_eval.py` | Ragas evaluation |
| `fetch_labels.py`, `build_index.py` | One-time data download and index build |
| `labels.json`, `faiss_index.faiss`, `faiss_index.pkl` | Data and precomputed vector index |
| `eval_questions.json`, `eval_results.csv` | Test set and latest scores |

## Run locally
```bash
pip install -r requirements.txt
mkdir .streamlit && echo 'GROQ_API_KEY = "gsk_your_key"' > .streamlit/secrets.toml
streamlit run app.py
```
To rebuild the data: `python fetch_labels.py && python build_index.py`.

## Deploy free on Streamlit Community Cloud
1. Create a public GitHub repo and upload **all files in this folder** (they are all at the top level).
2. On share.streamlit.io: Create app → pick the repo, branch `main`, main file `app.py`.
3. Advanced settings → Secrets: `GROQ_API_KEY = "gsk_..."` (get a free key at console.groq.com). Never commit the key.

*For information only, not medical advice.*
