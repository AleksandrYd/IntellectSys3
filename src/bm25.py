"""Лексический BM25: Lucene IDF, k1=1.2, b=0.75, токенизация из методички."""

from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

from corpus import document_text, load_corpus
from ranking import ranked_hits

TOKEN_RE = re.compile(r"[a-z0-9]+")
K1 = 1.2
B = 0.75


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def lucene_idf(n_docs: int, df: int) -> float:
    return float(np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)))


def tf_component(tf: float, length: int, avgdl: float, k1: float = K1, b: float = B) -> float:
    denom = tf + k1 * (1.0 - b + b * length / avgdl)
    if denom == 0.0:
        return 0.0
    return tf * (k1 + 1.0) / denom


class BM25Index:
    def __init__(self, k1: float = K1, b: float = B) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.doc_ids: list[str] = []
        self.lengths: list[int] = []
        self.avgdl = 0.0
        self.n_docs = 0
        self.df: dict[str, int] = {}
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

    def build(self, texts: list[tuple[str, str]]) -> None:
        self.doc_ids = []
        self.lengths = []
        self.df = {}
        self.postings = defaultdict(list)
        for doc_id, text in texts:
            tokens = tokenize(text)
            tf: dict[str, int] = {}
            for token in tokens:
                tf[token] = tf.get(token, 0) + 1
            index = len(self.doc_ids)
            self.doc_ids.append(str(doc_id))
            self.lengths.append(len(tokens))
            for token, count in tf.items():
                self.df[token] = self.df.get(token, 0) + 1
                self.postings[token].append((index, count))
        self.n_docs = len(self.doc_ids)
        if self.n_docs == 0:
            raise SystemExit("пустой корпус BM25")
        self.avgdl = float(np.mean(np.asarray(self.lengths, dtype=np.float64)))

    def score_query(self, query: str) -> dict[str, float]:
        terms = list(dict.fromkeys(tokenize(query)))
        scores: dict[int, float] = defaultdict(float)
        for term in terms:
            df = self.df.get(term, 0)
            if df == 0:
                continue
            idf = lucene_idf(self.n_docs, df)
            for doc_index, tf in self.postings[term]:
                scores[doc_index] += idf * tf_component(
                    float(tf),
                    self.lengths[doc_index],
                    self.avgdl,
                    self.k1,
                    self.b,
                )
        return {self.doc_ids[index]: float(np.float64(score)) for index, score in scores.items() if score > 0.0}

    def search(self, query: str, top: int = 20) -> list[dict]:
        return ranked_hits(self.score_query(query), top=top, min_score=0.0)


def score_pair(
    query_terms: list[str],
    doc_tokens: list[str],
    df: dict[str, int],
    n_docs: int,
    avgdl: float,
    k1: float = K1,
    b: float = B,
) -> float:
    """Прямой пересчёт без индекса — для сверки на игрушечном корпусе."""
    tf: dict[str, int] = {}
    for token in doc_tokens:
        tf[token] = tf.get(token, 0) + 1
    length = len(doc_tokens)
    score = np.float64(0.0)
    for term in dict.fromkeys(query_terms):
        if df.get(term, 0) == 0 or tf.get(term, 0) == 0:
            continue
        score += np.float64(lucene_idf(n_docs, df[term])) * np.float64(
            tf_component(float(tf[term]), length, avgdl, k1, b)
        )
    return float(score)


def build_corpus_index() -> BM25Index:
    corpus = load_corpus()
    index = BM25Index()
    texts = [(doc_id, document_text(doc)) for doc_id, doc in corpus.items()]
    index.build(texts)
    return index
