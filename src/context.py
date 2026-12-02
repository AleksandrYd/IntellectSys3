"""Сборка контекста в бюджете токенов после шаблона диалога."""

from prompts import messages


def take_sentences(doc: dict, indexes: list[int]) -> dict:
    chosen = {index for index in indexes}
    return {
        "doc_id": doc["doc_id"],
        "title": doc["title"],
        "sentences": [sentence for sentence in doc["sentences"] if sentence["idx"] in chosen],
    }


def assemble(
    claim_text: str,
    ranked_docs: list[dict],
    mode: str,
    budget_tokens: int,
    count_tokens,
) -> tuple[list[dict], list[dict], int]:
    selected: list[dict] = []

    def token_count(docs: list[dict]) -> int:
        return count_tokens(messages(claim_text, docs, mode))

    if token_count([]) > budget_tokens:
        raise SystemExit("инструкция и утверждение сами не входят в бюджет")

    for doc in ranked_docs:
        full = take_sentences(doc, [sentence["idx"] for sentence in doc["sentences"]])
        if token_count(selected + [full]) <= budget_tokens:
            selected.append(full)
            continue
        partial: list[int] = []
        for sentence in doc["sentences"]:
            trial = take_sentences(doc, partial + [sentence["idx"]])
            if token_count(selected + [trial]) <= budget_tokens:
                partial.append(sentence["idx"])
            else:
                break
        if partial:
            selected.append(take_sentences(doc, partial))
        break

    built = messages(claim_text, selected, mode)
    return selected, built, token_count(selected)


def transmitted_map(documents: list[dict]) -> dict[str, set[int]]:
    return {
        doc["doc_id"]: {sentence["idx"] for sentence in doc["sentences"]}
        for doc in documents
    }
