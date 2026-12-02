"""Чтение корпуса и утверждений. Поиск не импортирует метки через retrieve_*."""

import json
from pathlib import Path

from data_prep import claim_label
from harness import ROOT, load_yaml


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_corpus() -> dict[str, dict]:
    corpus = {}
    for row in read_jsonl(ROOT / "data" / "raw" / "corpus.jsonl"):
        doc_id = str(row["doc_id"])
        corpus[doc_id] = {
            "doc_id": doc_id,
            "title": row["title"],
            "sentences": [
                {"idx": index, "text": text}
                for index, text in enumerate(row["abstract"])
            ],
        }
    if not corpus:
        raise SystemExit("корпус пуст")
    return corpus


def document_text(doc: dict) -> str:
    body = " ".join(sentence["text"] for sentence in doc["sentences"])
    return doc["title"] + "\n" + body


def load_claims(name: str) -> list[dict]:
    return read_jsonl(ROOT / "data" / "raw" / name)


def manifest() -> dict:
    return json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))


def manifest_ids(split: str) -> list[int]:
    selection = manifest()["scifact"]["selection"]
    if split == "dev":
        return list(selection["dev_ids"])
    if split == "holdout":
        return list(selection["holdout_ids"])
    if split == "dev_labeled":
        labels = labels_by_id()
        return [claim_id for claim_id in selection["dev_ids"] if labels[str(claim_id)] != "NOINFO"]
    raise SystemExit(f"неизвестный split {split}")


def labels_by_id() -> dict[str, str]:
    labels = {}
    for claim in load_claims("claims_dev.jsonl"):
        label = claim_label(claim)
        if label is not None:
            labels[str(claim["id"])] = label
    return labels


def claims_by_id(name: str = "claims_dev.jsonl") -> dict[str, dict]:
    return {str(claim["id"]): claim for claim in load_claims(name)}


def gold_rationales(claim: dict) -> dict[str, list[set[int]]]:
    grouped: dict[str, list[set[int]]] = {}
    for doc_id, items in claim.get("evidence", {}).items():
        groups = []
        for item in items:
            groups.append({int(number) for number in item["sentences"]})
        grouped[str(doc_id)] = groups
    return grouped


def relevant_doc_ids(claim: dict) -> set[str]:
    return set(gold_rationales(claim))


def endpoint_config() -> dict:
    return load_yaml(ROOT / "endpoint.yaml")


def select_claims(split: str) -> list[dict]:
    wanted = {str(claim_id) for claim_id in manifest_ids(split)}
    claims = [claim for claim in load_claims("claims_dev.jsonl") if str(claim["id"]) in wanted]
    order = {str(claim_id): index for index, claim_id in enumerate(manifest_ids(split))}
    claims.sort(key=lambda claim: order[str(claim["id"])])
    if len(claims) != len(wanted):
        raise SystemExit("не все утверждения разбиения найдены")
    return claims
