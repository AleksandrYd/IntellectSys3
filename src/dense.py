"""Плотный поиск по индексу ЛР2. Эталон в функцию не передаётся."""

import time

import numpy as np
from sentence_transformers import SentenceTransformer

from corpus import load_corpus
from harness import ROOT, file_sha256

INDEX_DIR = ROOT / "data" / "index"
FALLBACK_QUERY = "Represent this sentence for searching relevant passages: "


def query_prompt(model: SentenceTransformer) -> str:
    prompts = getattr(model, "prompts", None) or {}
    return prompts.get("query") or FALLBACK_QUERY


def load_index() -> tuple[np.ndarray, list[str], dict]:
    embeddings = np.load(INDEX_DIR / "embeddings.npy")
    import json

    doc_ids = json.loads((INDEX_DIR / "doc_ids.json").read_text(encoding="utf-8"))
    passport = json.loads((INDEX_DIR / "passport.json").read_text(encoding="utf-8"))
    digest = file_sha256(INDEX_DIR / "embeddings.npy")
    if digest != passport["matrix_sha256"]:
        raise SystemExit("хеш матрицы не совпал с паспортом")
    if len(doc_ids) != embeddings.shape[0]:
        raise SystemExit("число doc_id не совпало с числом строк")
    return embeddings, [str(doc_id) for doc_id in doc_ids], passport


class DenseRetriever:
    def __init__(self) -> None:
        import torch

        torch.set_num_threads(8)
        self.embeddings, self.doc_ids, self.passport = load_index()
        self.corpus = load_corpus()
        self.model = SentenceTransformer(self.passport["model"], local_files_only=True)
        self.prompt = self.passport["query_prefix"] or query_prompt(self.model)
        self.doc_ids_int = np.array([int(doc_id) for doc_id in self.doc_ids], dtype=np.int64)

    def encode_query(self, claim_text: str) -> np.ndarray:
        vector = self.model.encode(
            [claim_text],
            prompt=self.prompt,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )[0].astype(np.float32)
        return vector

    def search(self, claim_text: str, k: int = 20) -> tuple[list[dict], float]:
        started = time.perf_counter()
        vector = self.encode_query(claim_text)
        scores = self.embeddings @ vector
        k = min(k, len(self.doc_ids))
        chosen = np.argpartition(-scores, k - 1)[:k]
        order = np.lexsort((self.doc_ids_int[chosen], -scores[chosen]))
        hits = []
        for rank, local in enumerate(order, start=1):
            index = int(chosen[int(local)])
            hits.append(
                {
                    "doc_id": self.doc_ids[index],
                    "score": float(scores[index]),
                    "rank": rank,
                }
            )
        return hits, time.perf_counter() - started

    def search_lr2_style(self, claim_text: str, k: int) -> list[dict]:
        """Тот же отбор, что в ЛР2: argpartition + argsort по оценке без doc_id."""
        vector = self.encode_query(claim_text)
        scores = self.embeddings @ vector
        k = min(k, len(self.doc_ids))
        chosen = np.argpartition(-scores, k - 1)[:k]
        order = chosen[np.argsort(-scores[chosen])]
        hits = []
        for rank, index in enumerate(order, start=1):
            hits.append(
                {
                    "doc_id": self.doc_ids[int(index)],
                    "score": float(scores[int(index)]),
                    "rank": rank,
                }
            )
        return hits

    def documents(self, hits: list[dict]) -> list[dict]:
        return [self.corpus[hit["doc_id"]] for hit in hits]
