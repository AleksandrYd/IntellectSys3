"""Reciprocal Rank Fusion по позициям в списках dense и BM25."""

from ranking import ranked_hits

DEFAULT_C = 60
DEFAULT_DEPTH = 20


def ranks_from_hits(hits: list[dict], depth: int = DEFAULT_DEPTH) -> dict[str, int]:
    mapping = {}
    for item in hits[:depth]:
        mapping[str(item["doc_id"])] = int(item["rank"])
    return mapping


def fuse(
    dense_hits: list[dict],
    bm25_hits: list[dict],
    depth: int = DEFAULT_DEPTH,
    c: float = DEFAULT_C,
    top: int = 20,
) -> list[dict]:
    dense_ranks = ranks_from_hits(dense_hits, depth)
    bm25_ranks = ranks_from_hits(bm25_hits, depth)
    scores: dict[str, float] = {}
    contrib: dict[str, dict] = {}
    for doc_id in set(dense_ranks) | set(bm25_ranks):
        rank_dense = dense_ranks.get(doc_id)
        rank_bm25 = bm25_ranks.get(doc_id)
        part_dense = 1.0 / (c + rank_dense) if rank_dense is not None else 0.0
        part_bm25 = 1.0 / (c + rank_bm25) if rank_bm25 is not None else 0.0
        scores[doc_id] = part_dense + part_bm25
        contrib[doc_id] = {
            "rank_dense": rank_dense,
            "rank_bm25": rank_bm25,
            "contrib_dense": part_dense,
            "contrib_bm25": part_bm25,
        }
    fused = ranked_hits(scores, top=top, min_score=None)
    for item in fused:
        item.update(contrib[item["doc_id"]])
    return fused


def rrf_ids(lists: list[list[str]], depth: int = DEFAULT_DEPTH, c: float = DEFAULT_C, top: int = 20) -> list[str]:
    scores: dict[str, float] = {}
    for ranked in lists:
        for rank, doc_id in enumerate(ranked[:depth], start=1):
            scores[str(doc_id)] = scores.get(str(doc_id), 0.0) + 1.0 / (c + rank)
    return [item["doc_id"] for item in ranked_hits(scores, top=top, min_score=None)]
