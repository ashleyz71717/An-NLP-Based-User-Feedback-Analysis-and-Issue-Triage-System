"""Lexical retrieval: BM25, TF-IDF cosine and Reciprocal Rank Fusion."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .models import Issue
from .preprocess import tokenize


class BM25:
    """Okapi BM25 over a fixed document set."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs: list[Counter[str]] = []
        self.doc_len: list[int] = []
        self.avgdl: float = 0.0
        self.df: Counter[str] = Counter()
        self.idf: dict[str, float] = {}

    def fit(self, corpus: list[list[str]]) -> "BM25":
        self.docs = [Counter(d) for d in corpus]
        self.doc_len = [len(d) for d in corpus]
        self.avgdl = sum(self.doc_len) / max(1, len(corpus))
        self.df = Counter()
        for doc in self.docs:
            for term in doc:
                self.df[term] += 1
        n = len(corpus)
        self.idf = {
            t: math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            for t, df in self.df.items()
        }
        return self

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for doc, dl in zip(self.docs, self.doc_len):
            s = 0.0
            for term in set(query):
                tf = doc.get(term, 0)
                if not tf:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1e-9))
                s += self.idf.get(term, 0.0) * tf * (self.k1 + 1) / denom
            out.append(s)
        return out


class Retriever:
    """Fuses BM25 and TF-IDF cosine with RRF for candidate issue recall."""

    def __init__(self, issues: list[Issue]):
        self.issues = issues
        self.texts = [i.searchable_text() for i in issues]
        self.tokens = [tokenize(t) for t in self.texts]
        self.bm25 = BM25().fit(self.tokens)
        self.vectorizer = TfidfVectorizer(
            tokenizer=lambda s: tokenize(s),
            token_pattern=None,
            lowercase=False,
            sublinear_tf=True,
        )
        self.matrix = self.vectorizer.fit_transform(self.texts)

    def tfidf_scores(self, text: str) -> np.ndarray:
        q = self.vectorizer.transform([text])
        return cosine_similarity(q, self.matrix)[0]

    def query(self, text: str, top_k: int = 5) -> list[dict]:
        q_tokens = tokenize(text)
        bm25 = np.array(self.bm25.scores(q_tokens))
        tfidf = self.tfidf_scores(text)
        bm25_order = np.argsort(-bm25)
        tfidf_order = np.argsort(-tfidf)
        rrf = np.zeros(len(self.issues))
        bm25_rank = {int(idx): rank + 1 for rank, idx in enumerate(bm25_order)}
        tfidf_rank = {int(idx): rank + 1 for rank, idx in enumerate(tfidf_order)}
        for idx in range(len(self.issues)):
            rrf[idx] = 1 / (60 + bm25_rank[idx]) + 1 / (60 + tfidf_rank[idx])
        order = np.argsort(-rrf)[:top_k]
        return [
            {
                "issue_id": self.issues[int(i)].issue_id,
                "rrf": float(rrf[int(i)]),
                "bm25": float(bm25[int(i)]),
                "tfidf": float(tfidf[int(i)]),
                "bm25_rank": bm25_rank[int(i)],
                "tfidf_rank": tfidf_rank[int(i)],
            }
            for i in order
        ]
