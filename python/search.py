import numpy as np

def cosine(a, b):
    dot = np.dot(a, b)
    na = np.dot(a, a)
    nb = np.dot(b, b)
    return dot / ((na * nb) ** 0.5 + 1e-12)


def search_top_k(query, docs, k=5):
    scores = []

    for i, doc in enumerate(docs):
        score = cosine(query, doc)
        scores.append((score, i))

    scores.sort(reverse=True, key=lambda x: x[0])

    return scores[:k]