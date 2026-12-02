"""Переранжирование 20 кандидатов RRF cross-encoder'ом MS MARCO MiniLM."""

from __future__ import annotations

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from corpus import document_text
from ranking import ranked_hits

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"


class CrossEncoderReranker:
    def __init__(self, name: str = MODEL_NAME) -> None:
        self.name = name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).eval().to(self.device)

    def score_pairs(self, claim_text: str, documents: list[dict]) -> list[float]:
        if not documents:
            return []
        texts = [document_text(doc) for doc in documents]
        batch = self.tokenizer(
            [claim_text] * len(texts),
            texts,
            truncation="only_second",
            max_length=512,
            padding=True,
            return_tensors="pt",
        )
        batch = {key: value.to(self.device) for key, value in batch.items()}
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        with torch.no_grad():
            logits = self.model(**batch).logits.squeeze(-1)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        if logits.ndim == 0:
            return [float(logits.detach().cpu())]
        return [float(value) for value in logits.detach().cpu().tolist()]

    def rerank(self, claim_text: str, candidates: list[dict], corpus: dict[str, dict]) -> list[dict]:
        docs = [corpus[item["doc_id"]] for item in candidates]
        scores = self.score_pairs(claim_text, docs)
        by_id = {item["doc_id"]: float(score) for item, score in zip(candidates, scores)}
        previous = {item["doc_id"]: item for item in candidates}
        ranked = ranked_hits(by_id, top=len(candidates), min_score=None)
        for item in ranked:
            source = previous[item["doc_id"]]
            item["rrf_rank"] = source["rank"]
            item["rrf_score"] = source["score"]
            item["rank_dense"] = source.get("rank_dense")
            item["rank_bm25"] = source.get("rank_bm25")
            item["contrib_dense"] = source.get("contrib_dense")
            item["contrib_bm25"] = source.get("contrib_bm25")
        return ranked
