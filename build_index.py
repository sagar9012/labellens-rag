"""Build the FAISS vector index from labels.json.  Run:  python build_index.py"""
import time
from rag import build_index

t = time.time()
n = build_index()
print(f"Indexed {n} chunks in {time.time() - t:.0f}s -> faiss_index.faiss / faiss_index.pkl")
