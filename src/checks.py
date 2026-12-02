"""Проверки до опытов: игрушечные BM25 и RRF, Dense vs ЛР2, неизменность множества CE."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bm25 import BM25Index, lucene_idf, score_pair, tokenize
from harness import ROOT
from metrics import hit_at_k, recall_at_k, rr_at_k
from rrf import fuse, rrf_ids


def check_ranking_metrics() -> None:
    relevant = {"a", "b"}
    ranked = ["x", "y", "a", "z", "b"]
    if hit_at_k(relevant, ranked, 3) != 1:
        raise SystemExit("Hit@3")
    if abs(recall_at_k(relevant, ranked, 3) - 0.5) > 1e-9:
        raise SystemExit("Recall@3")
    if abs(rr_at_k(relevant, ranked, 3) - (1 / 3)) > 1e-9:
        raise SystemExit("RR@3")


def check_bm25_toy() -> dict:
    docs = [
        ("1", "ALDH1 marker of breast cancer"),
        ("2", "breast cancer outcomes"),
        ("3", "ALDH1 ALDH1 expression in cells"),
    ]
    index = BM25Index()
    index.build([(doc_id, text) for doc_id, text in docs])
    tokenized = {doc_id: tokenize(text) for doc_id, text in docs}
    df: dict[str, int] = {}
    for tokens in tokenized.values():
        for term in set(tokens):
            df[term] = df.get(term, 0) + 1
    n_docs = 3
    avgdl = sum(len(tokens) for tokens in tokenized.values()) / n_docs

    def expect(query: str) -> dict[str, float]:
        query_terms = tokenize(query)
        expected = {}
        for doc_id, tokens in tokenized.items():
            expected[doc_id] = score_pair(query_terms, tokens, df, n_docs, avgdl)
        got = index.score_query(query)
        for doc_id, value in expected.items():
            if value <= 0:
                if doc_id in got:
                    raise SystemExit(f"лишний документ {doc_id} для {query}")
                continue
            if abs(got[doc_id] - value) > 1e-12:
                raise SystemExit(f"BM25 {doc_id}: {got[doc_id]} != {value}")
        return expected

    once = expect("ALDH1")
    tf_twice = tokenized["3"].count("aldh1")
    if tf_twice != 2:
        raise SystemExit("в третьем документе aldh1 должен встретиться дважды")
    if once["3"] <= once["1"]:
        raise SystemExit("повтор редкого слова должен поднять документ 3 выше документа 1")
    both = expect("ALDH1 breast")
    empty = index.search("zzzznotaterm", top=20)
    if empty:
        raise SystemExit("запрос без совпадений должен давать пустой список")

    idf_aldh1 = lucene_idf(3, 2)
    if abs(idf_aldh1 - math.log(1.0 + (3 - 2 + 0.5) / (2 + 0.5))) > 1e-12:
        raise SystemExit("IDF Lucene")

    ranked_once = [item["doc_id"] for item in index.search("ALDH1", top=20)]
    if ranked_once != ["3", "1"]:
        raise SystemExit(f"неожиданный порядок BM25 для ALDH1: {ranked_once}")
    return {
        "scores_aldh1": once,
        "scores_both": both,
        "idf_aldh1": idf_aldh1,
        "empty_query_hits": 0,
    }


def check_rrf_toy() -> dict:
    dense = [
        {"doc_id": "10", "score": 0.9, "rank": 1},
        {"doc_id": "20", "score": 0.8, "rank": 2},
        {"doc_id": "30", "score": 0.7, "rank": 3},
        {"doc_id": "40", "score": 0.6, "rank": 4},
    ]
    bm25 = [
        {"doc_id": "40", "score": 5.0, "rank": 1},
        {"doc_id": "50", "score": 4.0, "rank": 2},
        {"doc_id": "30", "score": 3.0, "rank": 3},
    ]
    fused = fuse(dense, bm25, depth=20, c=60, top=20)
    by_id = {item["doc_id"]: item for item in fused}
    only_first = by_id["10"]["score"]
    both = by_id["40"]["score"]
    if both <= only_first:
        raise SystemExit("документ из обоих списков должен обойти документ, который был первым только в одном")
    ids = rrf_ids(
        [["10", "20", "30", "40"], ["40", "50", "30"]],
        depth=20,
        c=60,
        top=20,
    )
    if ids[0] != fused[0]["doc_id"]:
        raise SystemExit("rrf_ids расходится с fuse")
    missing_contrib = by_id["10"]["contrib_bm25"]
    if missing_contrib != 0.0:
        raise SystemExit("нет в списке BM25 — вклад 0, а не 1/(60+21)")
    return {
        "order": [item["doc_id"] for item in fused],
        "score_only_dense_first": only_first,
        "score_in_both": both,
    }


def check_ce_set_invariant() -> None:
    candidates = [{"doc_id": str(i), "score": 1.0 / i, "rank": i} for i in range(1, 21)]
    shuffled_scores = {item["doc_id"]: (21 - int(item["doc_id"])) for item in candidates}
    from ranking import ranked_hits

    reranked = ranked_hits(shuffled_scores, top=20, min_score=None)
    before = {item["doc_id"] for item in candidates}
    after = {item["doc_id"] for item in reranked}
    if before != after:
        raise SystemExit("переранжирование изменило множество кандидатов")
    if len(reranked) != 20:
        raise SystemExit("после CE должно остаться 20 документов")


def check_dense_top5() -> dict:
    from dense import DenseRetriever
    from harness import read_jsonl

    lr2 = Path(
        r"C:\Users\NoFi\Desktop\инженерноеобразование\Мага\интеллектуальные системы\практика 2"
        r"\runs\exp2_retrieval\results.jsonl"
    )
    rows = read_jsonl(lr2)
    retriever = DenseRetriever()
    mismatches = []
    checked = 0
    for row in rows[:15]:
        claim_id = str(row["claim_id"])
        from corpus import claims_by_id

        text = claims_by_id()[claim_id]["claim"]
        ours = retriever.search_lr2_style(text, 5)
        theirs = [item["doc_id"] for item in row["retrieved"][:5]]
        ours_ids = [item["doc_id"] for item in ours[:5]]
        checked += 1
        if ours_ids != theirs:
            mismatches.append({"claim_id": claim_id, "ours": ours_ids, "lr2": theirs})
    if mismatches:
        raise SystemExit(f"Dense top-5 не совпал с ЛР2: {mismatches[:3]}")
    top20, _elapsed = retriever.search(claims_by_id()[str(rows[0]["claim_id"])]["claim"], 20)
    if len(top20) != 20:
        raise SystemExit("Dense должен возвращать 20 документов")
    return {"checked": checked, "mismatches": 0, "first_claim_top20": len(top20)}


def main() -> None:
    check_ranking_metrics()
    bm25 = check_bm25_toy()
    rrf = check_rrf_toy()
    check_ce_set_invariant()
    dense = check_dense_top5()
    payload = {"checks": "ok", "bm25_toy": bm25, "rrf_toy": rrf, "dense_vs_lr2": dense}
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    (ROOT / "report" / "checks.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
