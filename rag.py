"""Core RAG logic: embeddings, FAISS vector store, retrieval and answer generation."""
import json, re
from pathlib import Path

from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

HERE = Path(__file__).parent
INDEX_NAME = "faiss_index"          # saved flat as faiss_index.faiss + faiss_index.pkl
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # free, runs on CPU (ONNX via fastembed)
CHUNK_SIZE, CHUNK_OVERLAP = 1200, 150

SECTION_TITLES = {
    "boxed_warning": "Boxed Warning", "indications_and_usage": "Indications and Usage",
    "dosage_and_administration": "Dosage and Administration", "dosage_forms_and_strengths": "Dosage Forms and Strengths",
    "contraindications": "Contraindications", "warnings_and_cautions": "Warnings and Precautions",
    "adverse_reactions": "Adverse Reactions", "drug_interactions": "Drug Interactions",
    "use_in_specific_populations": "Use in Specific Populations", "pregnancy": "Pregnancy", "lactation": "Lactation",
    "pediatric_use": "Pediatric Use", "geriatric_use": "Geriatric Use", "renal_impairment": "Renal Impairment",
    "hepatic_impairment": "Hepatic Impairment", "overdosage": "Overdosage", "description": "Description",
    "clinical_pharmacology": "Clinical Pharmacology", "mechanism_of_action": "Mechanism of Action",
    "pharmacokinetics": "Pharmacokinetics", "clinical_studies": "Clinical Studies", "how_supplied": "How Supplied",
    "storage_and_handling": "Storage and Handling",
}

_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)


def get_embeddings():
    return FastEmbedEmbeddings(model_name=EMBED_MODEL)


def load_labels():
    return json.loads((HERE / "labels.json").read_text())


def label_to_docs(label):
    """Split each label section into chunks. The drug + section name is put in front of every
    chunk so the embedding 'knows' which drug a chunk is about (helps retrieval a lot)."""
    docs = []
    for key, text in label["sections"].items():
        section = SECTION_TITLES.get(key, key)
        for i, chunk in enumerate(_splitter.split_text(text)):
            header = f"Drug: {label['drug']} ({label['generic_name']}). Section: {section}.\n"
            docs.append(Document(page_content=header + chunk, metadata={
                "drug": label["drug"], "generic_name": label["generic_name"], "section": section,
                "source": label["url"], "chunk": i}))
    return docs


_PDF_HEADING = re.compile(r"\b(?:\d{1,2}\s+)?(" + "|".join(sorted(
    {t.upper() for t in SECTION_TITLES.values()} | {"WARNINGS AND PRECAUTIONS", "BOXED WARNING", "WARNING"},
    key=len, reverse=True)) + r")\b(?=\s+[A-Z0-9•])")


def pdf_to_docs(file, name):
    """Turn an uploaded label PDF into chunks. Label PDFs use standard upper-case section headings
    (e.g. '4 CONTRAINDICATIONS'), so we split at those headings and keep the section + page as metadata."""
    from pypdf import PdfReader
    text, page_starts = "", []
    for page in PdfReader(file).pages:
        page_starts.append(len(text))
        text += re.sub(r"\s+", " ", page.extract_text() or "").strip() + " "
    page_of = lambda pos: sum(1 for p in page_starts if p <= pos)
    cuts = [(m.start(), m.group(1).title()) for m in _PDF_HEADING.finditer(text)]
    cuts = [(0, "Start")] + cuts + [(len(text), None)]
    docs = []
    for (pos, section), (nxt, _) in zip(cuts, cuts[1:]):
        for i, chunk in enumerate(_splitter.split_text(text[pos:nxt])):
            label = f"{section} (page {page_of(pos)})"
            docs.append(Document(page_content=f"Document: {name}. Section: {section}.\n" + chunk, metadata={
                "drug": name, "generic_name": "", "section": label, "source": name, "chunk": i}))
    return docs


def build_index():
    docs = [d for lab in load_labels() for d in label_to_docs(lab)]
    store = FAISS.from_documents(docs, get_embeddings())
    store.save_local(str(HERE), INDEX_NAME)
    return len(docs)


def load_index(embeddings=None):
    return FAISS.load_local(str(HERE), embeddings or get_embeddings(), INDEX_NAME,
                            allow_dangerous_deserialization=True)  # safe: we built this file ourselves


def detect_drugs(question, labels):
    """Find drug names (brand or generic) mentioned in the question."""
    q = question.lower()
    hits = []
    for lab in labels:
        names = [lab["drug"]] + [g.strip() for g in re.split(r"[,;]| and ", lab["generic_name"]) if g.strip()]
        if any(re.search(r"\b" + re.escape(n.lower().split()[0]) + r"\b", q) for n in names if n):
            hits.append(lab["drug"])
    return hits


class HybridRetriever:
    """Hybrid search = dense (FAISS embeddings, good at meaning) + sparse (BM25, good at exact
    words like drug names, doses, 'boxed warning'). The two rankings are merged with
    Reciprocal Rank Fusion (RRF)."""

    def __init__(self, store):
        from rank_bm25 import BM25Okapi
        self.store = store
        self.docs = list(store.docstore._dict.values())
        self.bm25 = BM25Okapi([_tokens(d.page_content) for d in self.docs])
        self.extra = []          # chunks from PDFs uploaded in the app

    def add_documents(self, docs):
        from rank_bm25 import BM25Okapi
        self.store.add_documents(docs)
        self.docs += docs
        self.bm25 = BM25Okapi([_tokens(d.page_content) for d in self.docs])

    def invoke(self, question, k=5, drugs=None):
        allowed = set(drugs) if drugs else None
        keep = (lambda m: m["drug"] in allowed) if allowed else None
        dense = self.store.similarity_search(question, k=20, fetch_k=600, filter=keep)
        scores = self.bm25.get_scores(_tokens(question))
        order = sorted(range(len(self.docs)), key=lambda i: -scores[i])
        sparse = [self.docs[i] for i in order if keep is None or keep(self.docs[i].metadata)][:20]
        rankings = [dense, sparse]
        wanted = guess_sections(question)
        if wanted:   # 3rd ranking: chunks from the label section the question is about
            rankings.append([d for d in dense + sparse if d.metadata["section"].split(" (page")[0].lower() in wanted])
        fused = {}
        for ranking in rankings:
            for rank, d in enumerate(ranking):
                key = d.page_content
                fused.setdefault(key, [d, 0.0])[1] += 1.0 / (60 + rank)
        return [d for d, _ in sorted(fused.values(), key=lambda x: -x[1])][:k]


SECTION_HINTS = {   # question words -> label section that usually holds the answer
    "Boxed Warning": ["boxed warning", "black box"],
    "Contraindications": ["contraindicat", "should not take", "should not use", "who cannot", "must not"],
    "Mechanism of Action": ["how does", "mechanism", "how it works", "work?"],
    "Storage and Handling": ["store", "storage", "refrigerat"],
    "How Supplied": ["supplied", "strengths available"],
    "Dosage and Administration": ["dose", "dosage", "how should", "how to take", "administer", "taken"],
    "Adverse Reactions": ["side effect", "adverse"],
    "Drug Interactions": ["interact", "together with", "combined with"],
    "Pregnancy": ["pregnan"], "Lactation": ["breastfeed", "lactation", "nursing"],
    "Overdosage": ["overdose"], "Indications and Usage": ["used for", "indicated", "indication", "treat"],
}


def guess_sections(question):
    q = question.lower()
    return {s.lower() for s, words in SECTION_HINTS.items() if any(w in q for w in words)}


def _tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a careful pharmaceutical information assistant. Answer ONLY using the FDA drug label "
     "excerpts below. Cite the excerpts you used with their numbers in square brackets, like [1] or [2][3]. "
     "If the excerpts do not contain the answer, say: \"I could not find this in the provided drug labels.\" "
     "Be concise and factual. Do not give personal medical advice.\n\nExcerpts:\n{context}"),
    ("human", "{question}"),
])


def format_context(docs):
    return "\n\n".join(f"[{i}] ({d.metadata['drug']} - {d.metadata['section']})\n{d.page_content}"
                       for i, d in enumerate(docs, start=1))


def answer(llm, docs, question):
    chain = PROMPT | llm | StrOutputParser()
    text = chain.invoke({"context": format_context(docs), "question": question})
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()   # some models show their reasoning


def get_llm(api_key, model="llama-3.3-70b-versatile", temperature=0.0):
    from langchain_groq import ChatGroq
    return ChatGroq(api_key=api_key, model=model, temperature=temperature, max_retries=3)
