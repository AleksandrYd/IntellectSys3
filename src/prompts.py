from pathlib import Path

from harness import ROOT

SYSTEM_FILES = {
    "rag": "system_rag.txt",
    "llm_only": "system_llm_only.txt",
    "oracle": "system_oracle.txt",
    "retrieval": "system_rag.txt",
}


def system_prompt(mode: str) -> str:
    path = ROOT / "prompts" / SYSTEM_FILES[mode]
    return path.read_text(encoding="utf-8").strip() + "\n"


def render_documents(documents: list[dict]) -> str:
    blocks = []
    for doc in documents:
        lines = [f"doc_id: {doc['doc_id']}", f"title: {doc['title']}"]
        for sentence in doc["sentences"]:
            lines.append(f"[{sentence['idx']}] {sentence['text']}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def user_message(claim_text: str, documents: list[dict], mode: str) -> str:
    if mode == "llm_only" or not documents:
        return f"Claim:\n{claim_text}\n"
    rendered = render_documents(documents)
    return f"Claim:\n{claim_text}\n\nDocuments:\n{rendered}\n"


def messages(claim_text: str, documents: list[dict], mode: str) -> list[dict]:
    return [
        {"role": "system", "content": system_prompt(mode)},
        {"role": "user", "content": user_message(claim_text, documents, mode)},
    ]


def prompt_text(rows: list[dict]) -> str:
    return "\n\n".join(f"{row['role']}:\n{row['content']}" for row in rows)
