"""BM25 + FAISS vector ranking + reciprocal rank fusion; offline hash baseline."""
from collections import Counter
from hashlib import blake2b
from math import log
import re
import faiss
import numpy as np
from .data import REPORTS, visible

STOP = frozenset("a an the and or what which for of is are was were how who to with in on about me tell show latest price prices market synthetic explain does do can why".split())

def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]

def hash_vectors(texts: list[str], dim: int = 512) -> np.ndarray:
    """Deterministic lexical vectors, not pretrained semantic embeddings."""
    output = np.zeros((len(texts), dim), dtype="float32")
    for i, text in enumerate(texts):
        for word, count in Counter(tokens(text)).items():
            index = int.from_bytes(blake2b(word.encode(), digest_size=8).digest(), "little") % dim
            output[i, index] += 1.0 + log(count)
    faiss.normalize_L2(output)
    return output

def semantic_vectors(texts, model):
    """Optional locally installed sentence-transformer model; never downloads implicitly."""
    vectors = np.ascontiguousarray(model.encode(texts, normalize_embeddings=True), dtype="float32")
    return vectors

def bm25(query: list[str], corpus: list[list[str]]) -> list[float]:
    k1, b = 1.5, .75
    n = len(corpus)
    avg = max(sum(map(len, corpus)) / max(n, 1), 1)
    scores = []
    for doc in corpus:
        counts = Counter(doc)
        score = 0.0
        for term in set(query):
            df = sum(term in other for other in corpus)
            tf = counts[term]
            if tf:
                idf = log(1 + (n - df + .5) / (df + .5))
                score += idf * tf * (k1 + 1) / (tf + k1 * (1-b+b*len(doc)/avg))
        scores.append(score)
    return scores

def search(query: str, role: str, k: int = 3, model=None) -> list[dict]:
    if not query.strip() or len(query) > 500 or not 1 <= k <= 5:
        raise ValueError("query must be 1–500 characters; k must be 1–5")
    docs = [d for d in REPORTS if visible(d["access"], role)]  # filter before indexing
    q = tokens(query)
    if not q:
        return []
    texts = [d["title"] + " " + d["text"] for d in docs]
    lexical = bm25(q, [tokens(t) for t in texts])
    embed = hash_vectors if model is None else lambda t: semantic_vectors(t, model)
    v = embed(texts)
    qv = embed([query])
    index = faiss.IndexFlatIP(v.shape[1])
    index.add(v)
    distances, indices = index.search(qv, len(docs))
    # Hash collisions alone cannot admit an irrelevant source in the offline baseline.
    if model is None:
        q_terms = set(q)
        candidates = {i for i, score in enumerate(lexical) if score > 0 and
                      len(q_terms & set(tokens(texts[i]))) / len(q_terms) > 0.5}
    else:
        q_terms = set(q)
        candidates = {i for i, score in enumerate(lexical) if score > 0 and
                      len(q_terms & set(tokens(texts[i]))) / len(q_terms) > 0.5} | {
            int(i) for score, i in zip(distances[0], indices[0]) if score >= .40 and i >= 0
        }
    lexrank = [i for i in sorted(candidates, key=lambda i: (-lexical[i], docs[i]["id"])) if lexical[i] > 0]
    vecrank = [int(i) for score, i in zip(distances[0], indices[0]) if i in candidates and score > 0]
    scores = Counter()
    for ranking in [lexrank, vecrank]:
        for rank, i in enumerate(ranking, 1):
            scores[i] += 1 / (60 + rank)
    order = sorted(scores, key=lambda i: (-scores[i], docs[i]["id"]))[:k]
    return [{"id": docs[i]["id"], "title": docs[i]["title"], "text": docs[i]["text"],
             "rrf_score": round(scores[i], 6), "backend": "lexical-hash" if model is None else "local-semantic"}
            for i in order]
