"""Общая сортировка выдачи: больше оценка, при равенстве меньший doc_id."""


def ranked_hits(scored: dict[str, float], top: int | None = None, min_score: float | None = 0.0) -> list[dict]:
    items = []
    for doc_id, score in scored.items():
        if min_score is not None and score <= min_score:
            continue
        items.append((score, int(doc_id), str(doc_id)))
    items.sort(key=lambda row: (-row[0], row[1]))
    if top is not None:
        items = items[:top]
    return [
        {"doc_id": doc_id, "score": float(score), "rank": index}
        for index, (score, _numeric, doc_id) in enumerate(items, start=1)
    ]
