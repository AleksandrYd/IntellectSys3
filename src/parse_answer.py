"""Разбор ответа модели. Схема ограничивает синтаксис, эта проверка — смысл ссылки."""

import json

ALLOWED = {"SUPPORT", "CONTRADICT", "NOINFO"}


def parse_raw(text: str) -> tuple[dict | None, str]:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None, "json"
    if not isinstance(payload, dict):
        return None, "not_object"
    if set(payload) != {"label", "doc_id", "sentences"}:
        return None, "fields"
    if payload["label"] not in ALLOWED:
        return None, "label"
    doc_id = payload["doc_id"]
    if doc_id is not None and not isinstance(doc_id, str):
        return None, "doc_id"
    sentences = payload["sentences"]
    if not isinstance(sentences, list) or any(
        isinstance(number, bool) or not isinstance(number, int) or number < 0 for number in sentences
    ):
        return None, "sentences"
    return {"label": payload["label"], "doc_id": doc_id, "sentences": sentences}, "ok"


def validate_context(parsed: dict, transmitted: dict[str, set[int]], mode: str) -> tuple[bool, str]:
    label = parsed["label"]
    if label == "NOINFO":
        if parsed["doc_id"] is not None or parsed["sentences"]:
            return False, "noinfo_must_be_empty"
        return True, "ok"
    if mode == "llm_only":
        return True, "ok"
    doc_id = parsed["doc_id"]
    if doc_id is None or doc_id not in transmitted:
        return False, "doc_not_transmitted"
    allowed = transmitted[doc_id]
    if not parsed["sentences"] or any(number not in allowed for number in parsed["sentences"]):
        return False, "sentence_not_transmitted"
    return True, "ok"
