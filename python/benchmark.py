import time
import ctypes
import numpy as np

def run_benchmark(lib, query, docs, threads):

    n_docs, dim = docs.shape

    results_cpp = np.zeros(n_docs, dtype=np.float64)

    # =========================
    # SERIAL PYTHON
    # =========================
    start = time.time()

    serial_scores = []
    for doc in docs:
        dot = np.dot(query, doc)
        norm = np.linalg.norm(query) * np.linalg.norm(doc)
        serial_scores.append(dot / (norm + 1e-10))

    t1 = time.time() - start

    # =========================
    # C++ OPENMP
    # =========================
    start = time.time()

    lib.cosine_similarity(
        query.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        docs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        results_cpp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n_docs,
        dim,
        threads
    )

    t2 = time.time() - start

    return serial_scores, results_cpp, t1, t2