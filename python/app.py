import streamlit as st
import numpy as np

from loader import load_bbc
from tfidf import build_vocab, compute_idf, tfidf
from search import search_top_k

# =========================
# CONFIG
# =========================

st.set_page_config(page_title="BBC Search Engine", layout="wide")

st.title("🔍 BBC News Search Engine")
st.caption("TF-IDF + Cosine Similarity + OpenMP backend")

# =========================
# CACHE MODEL (IMPORTANT)
# =========================

@st.cache_data
def load_model():
    docs = load_bbc("../data/BBC News Summary")

    vocab = build_vocab(docs)
    idf = compute_idf(docs, vocab)
    vectors = tfidf(docs, vocab, idf)

    return docs, vocab, idf, vectors

with st.spinner("Loading model... (first run only)"):
    docs, vocab, idf, vectors = load_model()

# 🔥 reduce size for UI speed
docs_small = np.array(vectors[1:500], dtype=np.float64)
docs_text = docs[1:500]

st.success("Model loaded ✔")

# =========================
# QUERY FUNCTION
# =========================

def build_query_vec(q):
    vec = np.zeros(len(vocab))
    tf = {}

    for w in q.lower().split():
        if w in vocab:
            tf[w] = tf.get(w, 0) + 1

    for w, c in tf.items():
        vec[vocab[w]] = c * idf[w]

    return vec

# =========================
# UI
# =========================

query = st.text_input("Enter your search query:")

col1, col2 = st.columns(2)

search_btn = col1.button("🔍 Search")
benchmark_btn = col2.button("⚡ Benchmark (optional)")

# =========================
# SEARCH
# =========================

if search_btn:

    if not query.strip():
        st.warning("Please enter a query")
    else:
        qvec = build_query_vec(query)

        results = search_top_k(qvec, docs_small, k=5)

        st.subheader("Top Results")

        for score, idx in results:
            st.markdown(f"""
            ---
            ### Score: {round(score, 4)}
            {docs_text[idx][:300]}
            """)
# =========================
# BENCHMARK (OPTIONAL)
# =========================

if benchmark_btn:

    if not query.strip():
        st.warning("Enter query first")
    else:
        qvec = build_query_vec(query)

        st.info("Benchmark runs in backend (check terminal logs for C++ OpenMP)")

        results = search_top_k(qvec, docs_small, k=5)

        st.success("Benchmark triggered ✔")

        for score, idx in results:
            st.write(f"{score:.4f} - {docs_text[idx][:200]}")