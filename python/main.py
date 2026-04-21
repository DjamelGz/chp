import os
import ctypes
import numpy as np
import matplotlib.pyplot as plt

from loader import load_bbc
from tfidf import build_vocab, compute_idf, tfidf
from search import search_top_k
from benchmark import run_benchmark

# =========================
# DLL PATH
# =========================

os.add_dll_directory(r"C:\Program Files (x86)\mingw64\bin")

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "..", "data")

print("DATA ROOT:", DATA)

def find_bbc(path):
    for f in os.listdir(path):
        if "bbc" in f.lower():
            return os.path.join(path, f)
    raise Exception("BBC dataset not found")

DATA_PATH = find_bbc(DATA)

dll_path = os.path.join(BASE, "..", "cpp", "cosine.dll")

lib = ctypes.CDLL(dll_path)
print("🔥 DLL LOADED OK")

# =========================
# ARG TYPES FIX
# =========================

lib.cosine_similarity.argtypes = [
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int
]

# =========================
# LOAD DATA
# =========================

docs_raw = load_bbc(DATA_PATH)
print("Docs loaded:", len(docs_raw))

vocab = build_vocab(docs_raw)
idf = compute_idf(docs_raw, vocab)
vectors = tfidf(docs_raw, vocab, idf)

print("TF-IDF ready")

# =========================
# DATA SPLIT
# =========================

query = np.array(vectors[0], dtype=np.float64)

docs_small = np.array(vectors[1:200], dtype=np.float64)
docs_text = docs_raw[1:200]

# =========================
# THREADS TEST
# =========================

threads_list = [1, 2, 4, 8]

serial_times = []
parallel_times = []

print("\n===== BENCHMARK =====")

for t in threads_list:

    serial, cpp, t1, t2 = run_benchmark(lib, query, docs_small, t)

    serial_times.append(t1)
    parallel_times.append(t2)

    print(f"\nThreads={t}")
    print(f"Serial   = {t1:.6f}s")
    print(f"Parallel = {t2:.6f}s")
    print(f"Speedup  = {t1/t2:.2f}")

# =========================
# GRAPH SPEEDUP
# =========================

speedup = [s / p for s, p in zip(serial_times, parallel_times)]

plt.figure()
plt.plot(threads_list, speedup, marker='o')
plt.title("OpenMP Speedup (REAL)")
plt.xlabel("Threads")
plt.ylabel("Speedup")
plt.grid()
plt.show()

# =========================
# SEARCH TEST
# =========================

print("\n===== TOP-K SEARCH =====")

results = search_top_k(query, docs_small, k=5)

for score, idx in results:
    print("\nScore:", round(score, 4))
    print("Doc:")
    print(" ".join(docs_text[idx].split()[:40]))
    print("-" * 50)

# =========================
# INTERACTIVE MODE
# =========================

print("\n===== SEARCH MODE =====")

while True:
    q = input("\nEnter query (exit): ")

    if q.lower() == "exit":
        break

    query_vec = np.zeros(len(vocab))
    tf = {}

    for w in q.lower().split():
        if w in vocab:
            tf[w] = tf.get(w, 0) + 1

    for w, c in tf.items():
        query_vec[vocab[w]] = c * idf[w]

    results = search_top_k(query_vec, docs_small, k=5)

    for score, idx in results:
        print(f"\nScore: {score:.4f}")
        print(" ".join(docs_text[idx].split()[:40]))
        print("-" * 50)