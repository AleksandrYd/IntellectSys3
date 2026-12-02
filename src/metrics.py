"""Метрики поиска и ответа. Единственное место, где эталон сравнивается с ответом."""

from corpus import gold_rationales


def hit_at_k(relevant: set[str], ranked: list[str], k: int) -> int:
    if k <= 0:
        return 0
    return int(len(relevant & set(ranked[:k])) > 0)


def recall_at_k(relevant: set[str], ranked: list[str], k: int) -> float:
    if not relevant or k <= 0:
        return 0.0
    return len(relevant & set(ranked[:k])) / len(relevant)


def rr_at_k(relevant: set[str], ranked: list[str], k: int) -> float:
    for index, doc_id in enumerate(ranked[:k], start=1):
        if doc_id in relevant:
            return 1.0 / index
    return 0.0


def contains_rationale(claim: dict, transmitted: dict[str, set[int]]) -> bool:
    for doc_id, groups in gold_rationales(claim).items():
        passed = transmitted.get(doc_id, set())
        for group in groups:
            if group and group.issubset(passed):
                return True
    return False


def citation_correct(claim: dict, parsed: dict | None, gold_label: str) -> bool:
    if parsed is None or gold_label not in {"SUPPORT", "CONTRADICT"}:
        return False
    if parsed.get("label") != gold_label:
        return False
    doc_id = parsed.get("doc_id")
    sentences = {int(number) for number in parsed.get("sentences", [])}
    for group in gold_rationales(claim).get(str(doc_id), []):
        if group and group.issubset(sentences):
            return True
    return False


def label_correct(parsed: dict | None, gold_label: str) -> bool:
    return parsed is not None and parsed.get("label") == gold_label


def class_recall(rows: list[dict], label: str) -> dict:
    selected = [row for row in rows if row["gold_label"] == label]
    correct = sum(1 for row in selected if row["label_correct"])
    return {"correct": correct, "n": len(selected), "recall": correct / len(selected) if selected else None}


def accuracy(rows: list[dict]) -> dict:
    correct = sum(1 for row in rows if row["label_correct"])
    return {"correct": correct, "n": len(rows), "accuracy": correct / len(rows) if rows else None}


def pairwise(left: dict[str, dict], right: dict[str, dict]) -> dict:
    ids = sorted(set(left) & set(right), key=lambda value: int(value))
    fixed = 0
    broken = 0
    for claim_id in ids:
        was = left[claim_id]["label_correct"]
        now = right[claim_id]["label_correct"]
        if (not was) and now:
            fixed += 1
        elif was and (not now):
            broken += 1
    n = len(ids)
    return {
        "n": n,
        "fixed": fixed,
        "broken": broken,
        "delta": (fixed - broken) / n if n else None,
    }
