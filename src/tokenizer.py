"""Подсчёт токенов тем же семейством токенизатора, что и серверная модель.

После шаблона диалога длина сверяется с usage.prompt_tokens. Если локальный
счёт отличается на постоянный сдвиг, бюджет собирается уже со сдвигом.
"""

from transformers import AutoTokenizer

_TOKENIZER = None
_OFFSET = 0


def get_tokenizer(name: str):
    global _TOKENIZER
    if _TOKENIZER is None:
        _TOKENIZER = AutoTokenizer.from_pretrained(name, local_files_only=True)
    return _TOKENIZER


def set_offset(offset: int) -> None:
    global _OFFSET
    _OFFSET = offset


def count_messages(tokenizer_name: str, rows: list[dict]) -> int:
    tokenizer = get_tokenizer(tokenizer_name)
    ids = tokenizer.apply_chat_template(rows, add_generation_prompt=True, tokenize=True)
    return len(ids) + _OFFSET
