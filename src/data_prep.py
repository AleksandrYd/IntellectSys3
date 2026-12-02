"""Скачивание SciFact, метки и разбиение dev/holdout.

Эталонные метки записываются в манифест и в claims, но поиск их не читает.
Модуль оценки читает claims отдельно от индекса.
"""

import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

from harness import ROOT, file_sha256, write_json

ARCHIVE_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
ARCHIVE_SHA256 = "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be"
NEEDED = ("corpus.jsonl", "claims_train.jsonl", "claims_dev.jsonl")


def claim_label(claim: dict) -> str | None:
    labels = {item["label"] for group in claim["evidence"].values() for item in group}
    if not claim["evidence"]:
        return "NOINFO"
    if len(labels) == 1:
        return labels.pop()
    return None


def split_dev(claims: list[dict], per_class: int = 30) -> tuple[list[int], list[int]]:
    by_class: dict[str, list[int]] = {}
    for claim in claims:
        label = claim_label(claim)
        if label is None:
            continue
        by_class.setdefault(label, []).append(claim["id"])
    dev: list[int] = []
    holdout: list[int] = []
    for label in ("SUPPORT", "CONTRADICT", "NOINFO"):
        ids = sorted(
            by_class[label],
            key=lambda i: hashlib.sha256(f"scifact:{i}".encode()).hexdigest(),
        )
        dev += ids[:per_class]
        holdout += ids[per_class:]
    return dev, holdout


def download_archive(destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and file_sha256(destination) == ARCHIVE_SHA256:
        return
    urllib.request.urlretrieve(ARCHIVE_URL, destination)
    digest = file_sha256(destination)
    if digest != ARCHIVE_SHA256:
        raise SystemExit(f"SHA-256 архива {digest} не совпал с методичкой")


def extract_needed(archive: Path, raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as handle:
        for member in handle.getmembers():
            name = Path(member.name).name
            if name.startswith("._") or name not in NEEDED:
                continue
            target = raw_dir / name
            source = handle.extractfile(member)
            if source is None:
                continue
            target.write_bytes(source.read())


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def validate_corpus(rows: list[dict]) -> None:
    ids = []
    for row in rows:
        for field in ("doc_id", "title", "abstract"):
            if field not in row:
                raise SystemExit(f"в корпусе нет поля {field}")
        if not isinstance(row["abstract"], list) or not row["abstract"]:
            raise SystemExit(f"пустая аннотация {row['doc_id']}")
        ids.append(str(row["doc_id"]))
    if len(ids) != len(set(ids)):
        raise SystemExit("doc_id в корпусе не уникальны")
    if not rows:
        raise SystemExit("корпус пуст")


def validate_claims(rows: list[dict]) -> list[dict]:
    seen = set()
    excluded = []
    for row in rows:
        for field in ("id", "claim", "evidence"):
            if field not in row:
                raise SystemExit(f"в утверждении нет поля {field}")
        if row["id"] in seen:
            raise SystemExit(f"повторяется id {row['id']}")
        seen.add(row["id"])
        label = claim_label(row)
        if label is None:
            excluded.append(
                {
                    "id": row["id"],
                    "reason": "у утверждения одновременно SUPPORT и CONTRADICT",
                }
            )
        elif label not in {"SUPPORT", "CONTRADICT", "NOINFO"}:
            raise SystemExit(f"недопустимая метка {label}")
    if not rows:
        raise SystemExit("файл утверждений пуст")
    return excluded


def prepare() -> dict:
    raw_dir = ROOT / "data" / "raw"
    archive = ROOT / "data" / "scifact.tar.gz"
    download_archive(archive)
    extract_needed(archive, raw_dir)

    corpus = load_jsonl(raw_dir / "corpus.jsonl")
    train = load_jsonl(raw_dir / "claims_train.jsonl")
    dev_claims = load_jsonl(raw_dir / "claims_dev.jsonl")
    validate_corpus(corpus)
    excluded_train = validate_claims(train)
    excluded_dev = validate_claims(dev_claims)
    dev_ids, holdout_ids = split_dev(dev_claims)

    labels = {}
    for claim in dev_claims:
        label = claim_label(claim)
        if label is not None:
            labels[str(claim["id"])] = label

    counts = {label: 0 for label in ("SUPPORT", "CONTRADICT", "NOINFO")}
    for label in labels.values():
        counts[label] += 1

    dev_counts = {label: 0 for label in counts}
    holdout_counts = {label: 0 for label in counts}
    for claim_id in dev_ids:
        dev_counts[labels[str(claim_id)]] += 1
    for claim_id in holdout_ids:
        holdout_counts[labels[str(claim_id)]] += 1

    manifest = {
        "scifact": {
            "source": ARCHIVE_URL,
            "version": "release/latest, снимок SHA-256 архива из методички ЛР2 на 25.09.2026",
            "archive_sha256": file_sha256(archive),
            "files": {
                name: {
                    "sha256": file_sha256(raw_dir / name),
                    "n": sum(1 for line in (raw_dir / name).open(encoding="utf-8") if line.strip()),
                }
                for name in NEEDED
            },
            "selection": {
                "corpus_kept": len(corpus),
                "claims_dev_total": len(dev_claims),
                "claims_dev_label_counts": counts,
                "excluded_dev": excluded_dev,
                "excluded_train": excluded_train,
                "rule": (
                    "В каждом классе claims_dev утверждения упорядочены по SHA-256 "
                    "строки scifact:<id>. Первые 30 каждого класса — dev, остальные — holdout. "
                    "Holdout в ЛР2 не используется."
                ),
                "dev_ids": dev_ids,
                "holdout_ids": holdout_ids,
                "dev_counts": dev_counts,
                "holdout_counts": holdout_counts,
            },
        }
    }
    write_json(ROOT / "data" / "manifest.json", manifest)
    expected_holdout = {"NOINFO": 82, "SUPPORT": 94, "CONTRADICT": 34}
    if dev_counts != {"SUPPORT": 30, "CONTRADICT": 30, "NOINFO": 30}:
        raise SystemExit(f"неожиданные размеры dev: {dev_counts}")
    if holdout_counts != expected_holdout:
        raise SystemExit(f"неожиданные размеры holdout: {holdout_counts}")
    return manifest


if __name__ == "__main__":
    manifest = prepare()
    print(json.dumps(manifest["scifact"]["selection"]["dev_counts"], ensure_ascii=False))
    print("holdout", manifest["scifact"]["selection"]["holdout_counts"])
    print("archive", manifest["scifact"]["archive_sha256"])
