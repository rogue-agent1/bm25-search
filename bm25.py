#!/usr/bin/env python3
"""BM25 — Okapi BM25 ranking function."""
import math, re, sys
from collections import Counter

class BM25:
    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1; self.b = b; self.docs = []; self.avgdl = 0; self.idf = {}; self.doc_freqs = []
    def _tokenize(self, text): return re.findall(r'\w+', text.lower())
    def index(self, documents):
        self.docs = documents; N = len(documents)
        self.doc_freqs = [Counter(self._tokenize(d)) for d in documents]
        doc_lens = [sum(df.values()) for df in self.doc_freqs]
        self.avgdl = sum(doc_lens) / N if N else 1
        self.doc_lens = doc_lens
        df = Counter()
        for freqs in self.doc_freqs:
            for t in freqs: df[t] += 1
        self.idf = {t: math.log((N - n + 0.5) / (n + 0.5) + 1) for t, n in df.items()}
    def score(self, query, doc_idx):
        tokens = self._tokenize(query); s = 0
        dl = self.doc_lens[doc_idx]; freqs = self.doc_freqs[doc_idx]
        for t in tokens:
            if t not in self.idf: continue
            tf = freqs.get(t, 0)
            s += self.idf[t] * (tf * (self.k1 + 1)) / (tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s
    def search(self, query, top_k=5):
        scores = [(self.score(query, i), i) for i in range(len(self.docs))]
        scores.sort(reverse=True)
        return [(self.docs[i], s) for s, i in scores[:top_k] if s > 0]

if __name__ == "__main__":
    docs = ["The quick brown fox jumps over the lazy dog",
            "Python is a great programming language for beginners",
            "Machine learning with neural networks and deep learning",
            "The fox and the hound become unlikely friends",
            "Deep reinforcement learning for game playing",
            "Natural language processing with transformers"]
    bm25 = BM25(); bm25.index(docs)
    for q in ["fox", "deep learning", "python language"]:
        results = bm25.search(q, 3)
        print(f"Query: '{q}'")
        for doc, score in results: print(f"  [{score:.3f}] {doc}")
        print()
