import math
from collections import Counter

def build_vocab(docs):
    vocab = {}
    idx = 0

    for doc in docs:
        for w in doc.split():
            if w not in vocab:
                vocab[w] = idx
                idx += 1

    return vocab


def compute_idf(docs, vocab):
    N = len(docs)
    df = Counter()

    for doc in docs:
        for w in set(doc.split()):
            if w in vocab:
                df[w] += 1

    return {w: math.log((N+1)/(df[w]+1)) + 1 for w in vocab}


def tfidf(docs, vocab, idf):
    vectors = []

    for doc in docs:
        tf = Counter(doc.split())
        vec = [0.0] * len(vocab)

        for w, c in tf.items():
            if w in vocab:
                vec[vocab[w]] = c * idf[w]

        vectors.append(vec)

    return vectors