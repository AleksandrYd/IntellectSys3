"""Генерация ответа при k=3. Меняется только список документов варианта поиска."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mlflow
import yaml

from context import assemble, transmitted_map
from corpus import claims_by_id, endpoint_config, labels_by_id, load_claims, load_corpus, select_claims
from harness import (
    ROOT,
    append_jsonl,
    commit_hash,
    file_sha256,
    load_yaml,
    now,
    package_versions,
    read_jsonl,
    setup_mlflow,
    write_json,
)
from llm_client import chat, make_client
from metrics import citation_correct, class_recall, contains_rationale, label_correct
from parse_answer import parse_raw, validate_context
from tokenizer import count_messages, set_offset


class CorpusLookup:
    def __init__(self) -> None:
        self.corpus = load_corpus()

    def documents(self, hits: list[dict]) -> list[dict]:
        return [self.corpus[str(hit["doc_id"])] for hit in hits]


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x100000, False, pid)
        if handle:
            ctypes.windll.kernel32.CloseHandle(handle)
            return True
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def acquire_run_lock(run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_dir = run_dir / ".running"
    pid_path = lock_dir / "pid"
    for _ in range(2):
        try:
            lock_dir.mkdir()
            pid_path.write_text(str(os.getpid()), encoding="utf-8")
            return
        except FileExistsError:
            old = 0
            if pid_path.exists():
                try:
                    old = int(pid_path.read_text(encoding="utf-8").strip())
                except ValueError:
                    old = 0
            if pid_alive(old) or old == 0:
                raise SystemExit(f"запуск {run_dir.name} уже идёт (pid {old})")
            shutil.rmtree(lock_dir)


def load_retrieval(path: Path) -> dict[str, dict]:
    mapping = {}
    for row in read_jsonl(path):
        mapping[str(row["claim_id"])] = row
    return mapping


def calibrate(client, endpoint: dict, tokenizer_name: str) -> int:
    rows = [
        {"role": "system", "content": "Reply with a short JSON object."},
        {"role": "user", "content": "Claim:\nWater boils at 100 C at sea level.\n"},
    ]
    local = count_messages(tokenizer_name, rows)
    result = chat(client, endpoint["model"], rows, max_tokens=16, temperature=0, use_schema=True)
    server = result["prompt_tokens_server"]
    offset = int(server - local)
    set_offset(offset)
    return offset


def score_rows(rows: list[dict], claims: dict[str, dict]) -> dict:
    labels = labels_by_id()
    evaluated = []
    for row in rows:
        claim = claims[str(row["claim_id"])]
        gold = labels[str(row["claim_id"])]
        parsed = row.get("parsed")
        transmitted = {item["doc_id"]: set(item["sentences"]) for item in row.get("transmitted", [])}
        evaluated.append(
            {
                "claim_id": str(row["claim_id"]),
                "gold_label": gold,
                "parsed": parsed,
                "label_correct": label_correct(parsed, gold),
                "citation_correct": citation_correct(claim, parsed, gold),
                "contains_rationale": contains_rationale(claim, transmitted) if gold != "NOINFO" else False,
                "generation_time_s": row.get("generation_time_s"),
            }
        )
    positive = [entry for entry in evaluated if entry["gold_label"] in {"SUPPORT", "CONTRADICT"}]
    from metrics import accuracy as accuracy_of

    metrics = {
        "n": len(evaluated),
        "n_positive": len(positive),
        "accuracy": accuracy_of(evaluated),
        "class_recall": {label: class_recall(evaluated, label) for label in ("SUPPORT", "CONTRADICT", "NOINFO")},
        "citation_rate": {
            "correct": sum(1 for entry in positive if entry["citation_correct"]),
            "n": len(positive),
            "rate": (
                sum(1 for entry in positive if entry["citation_correct"]) / len(positive) if positive else None
            ),
        },
        "rationale_rate": {
            "correct": sum(1 for entry in positive if entry["contains_rationale"]),
            "n": len(positive),
            "rate": (
                sum(1 for entry in positive if entry["contains_rationale"]) / len(positive) if positive else None
            ),
        },
        "parse_fail": sum(1 for entry in evaluated if entry["parsed"] is None),
    }
    times = [entry["generation_time_s"] for entry in evaluated if entry["generation_time_s"] is not None]
    if times:
        metrics["mean_generation_time_s"] = sum(times) / len(times)
        metrics["generation_time_min_s"] = min(times)
        metrics["generation_time_max_s"] = max(times)
    return metrics


def run_one(claim, hits, retriever, client, endpoint, config, tokenizer_name, variant, warmup, results_path) -> None:
    ranked_docs = retriever.documents(hits)
    selected, built, n_tokens = assemble(
        claim["claim"],
        ranked_docs,
        "rag",
        int(config["budget_tokens"]),
        lambda messages: count_messages(tokenizer_name, messages),
    )
    if n_tokens > int(config["budget_tokens"]):
        raise SystemExit(f"промпт {claim['id']} длиннее бюджета: {n_tokens}")
    try:
        generated = chat(
            client,
            endpoint["model"],
            built,
            max_tokens=int(config["max_output_tokens"]),
            temperature=float(config["temperature"]),
            use_schema=bool(config["response_format"]),
        )
        parsed, status = parse_raw(generated["text"])
        error = None
        if parsed is not None:
            ok, reason = validate_context(parsed, transmitted_map(selected), "rag")
            if not ok:
                parsed = None
                status = reason
    except Exception as error_value:
        generated = {
            "text": "",
            "finish_reason": None,
            "generation_time_s": None,
            "prompt_tokens_server": None,
            "output_tokens": None,
        }
        parsed = None
        status = "call_error"
        error = str(error_value)
    row = {
        "claim_id": claim["id"],
        "warmup": warmup,
        "variant": variant,
        "k": int(config["k"]),
        "retrieved": hits,
        "transmitted": [
            {"doc_id": doc["doc_id"], "sentences": [sentence["idx"] for sentence in doc["sentences"]]}
            for doc in selected
        ],
        "prompt_tokens": n_tokens,
        "prompt_tokens_server": generated.get("prompt_tokens_server"),
        "raw_response": generated["text"],
        "parsed": parsed,
        "parse_status": status,
        "error": error,
        "generation_time_s": generated["generation_time_s"],
        "output_tokens": generated.get("output_tokens"),
        "finish_reason": generated.get("finish_reason"),
    }
    append_jsonl(results_path, row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    config = load_yaml(ROOT / args.config)
    endpoint = endpoint_config()
    config["resolved_endpoint"] = {
        "base_url": endpoint["base_url"],
        "model": endpoint["model"],
        "server": endpoint["server"],
        "server_version": endpoint["server_version"],
        "weight_format": endpoint["weight_format"],
        "source_model": endpoint["source_model"],
        "weight_sha256": endpoint["weight_sha256"],
        "tokenizer": endpoint["tokenizer"],
    }
    run_id = config["run_id"]
    run_dir = ROOT / "runs" / run_id
    acquire_run_lock(run_dir)
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    head = commit_hash(require_clean=args.final)
    metadata = {
        "run_id": run_id,
        "lab": "lr3",
        "series": config["series"],
        "status": "running",
        "started_at": now(),
        "finished_at": None,
        "commit": head,
        "seed": config["seed"],
        "python": sys.version.split()[0],
        "packages": package_versions(
            ["numpy", "sentence-transformers", "torch", "mlflow", "openai", "transformers", "PyYAML"]
        ),
        "device": "cpu",
        "input_sha256": {
            "manifest": file_sha256(ROOT / "data" / "manifest.json"),
            "retrieval": file_sha256(ROOT / config["retrieval_results"]),
        },
        "model": config["resolved_endpoint"],
        "error": None,
    }
    write_json(run_dir / "metadata.json", metadata)
    retriever = CorpusLookup()
    retrieval = load_retrieval(ROOT / config["retrieval_results"])
    variant = config["variant"]
    if variant == "selected":
        selection = json.loads((ROOT / config["selection"]).read_text(encoding="utf-8"))
        variant = selection["selected"]
        config["resolved_variant"] = variant
        metadata["selected_variant"] = variant
        write_json(run_dir / "metadata.json", metadata)
    claims = select_claims(config["split"])
    if args.limit:
        claims = claims[: args.limit]
    results_path = run_dir / "results.jsonl"
    done = {str(row["claim_id"]) for row in read_jsonl(results_path)}
    tokenizer_name = endpoint["tokenizer"]
    client = make_client(endpoint["base_url"], endpoint["api_key"])
    offset = calibrate(client, endpoint, tokenizer_name)
    metadata["tokenizer_offset"] = offset
    write_json(run_dir / "metadata.json", metadata)

    warmup = load_claims("claims_train.jsonl")[0]
    warmup_hits = [{"doc_id": doc_id} for doc_id in list(retriever.corpus)[:3]]
    try:
        run_one(
            warmup,
            warmup_hits,
            retriever,
            client,
            endpoint,
            config,
            tokenizer_name,
            variant,
            True,
            run_dir / "warmup.jsonl",
        )
    except Exception as error:
        metadata["status"] = "failed"
        metadata["error"] = f"прогрев: {error}"
        metadata["finished_at"] = now()
        write_json(run_dir / "metadata.json", metadata)
        raise

    try:
        for claim in claims:
            if str(claim["id"]) in done:
                continue
            found = retrieval[str(claim["id"])]
            hits = found[variant][: int(config["k"])]
            run_one(
                claim,
                hits,
                retriever,
                client,
                endpoint,
                config,
                tokenizer_name,
                variant,
                False,
                results_path,
            )
    except Exception as error:
        metadata["status"] = "failed"
        metadata["error"] = str(error)
        metadata["finished_at"] = now()
        write_json(run_dir / "metadata.json", metadata)
        raise

    rows = read_jsonl(results_path)
    if len(rows) != len(claims):
        raise SystemExit(f"в results.jsonl {len(rows)} строк, ожидалось {len(claims)}")
    metrics = score_rows(rows, claims_by_id())
    write_json(run_dir / "metrics.json", metrics)
    metadata["status"] = "completed"
    metadata["finished_at"] = now()
    write_json(run_dir / "metadata.json", metadata)
    setup_mlflow()
    with mlflow.start_run(run_name=run_id):
        mlflow.set_tags(
            {
                "lab": "lr3",
                "series": config["series"],
                "commit": head,
                "model": metadata["model"]["model"],
            }
        )
        mlflow.log_params({"variant": variant, "split": config["split"], "k": config["k"]})
        accuracy = metrics["accuracy"]
        if accuracy.get("accuracy") is not None:
            mlflow.log_metric("accuracy", accuracy["accuracy"])
        mlflow.log_artifacts(str(run_dir))
    print(run_id, "completed", metrics["accuracy"])
    lock = run_dir / ".running"
    if lock.exists():
        shutil.rmtree(lock)


if __name__ == "__main__":
    main()
