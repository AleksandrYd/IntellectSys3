"""Поиск четырёх вариантов. Эталон читается только при подсчёте метрик после записи выдачи."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mlflow
import numpy as np

from bm25 import build_corpus_index
from corpus import claims_by_id, labels_by_id, load_claims, select_claims
from dense import DenseRetriever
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
from metrics import hit_at_k, recall_at_k, rr_at_k
from rerank import CrossEncoderReranker
from rrf import fuse


def median_range(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "median": None, "min": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(array.size),
        "median": float(np.median(array)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


def retrieval_metrics(rows: list[dict], known: dict[str, dict], labels: dict[str, str], key: str) -> dict:
    positive = []
    for row in rows:
        gold = labels[str(row["claim_id"])]
        if gold not in {"SUPPORT", "CONTRADICT"}:
            continue
        ranked = [item["doc_id"] for item in row[key]]
        relevant = {str(doc_id) for doc_id in known[str(row["claim_id"])].get("evidence", {})}
        positive.append((relevant, ranked))
    result = {"n": len(positive)}
    for k in (3, 20):
        hits = [hit_at_k(relevant, ranked, k) for relevant, ranked in positive]
        recalls = [recall_at_k(relevant, ranked, k) for relevant, ranked in positive]
        rrs = [rr_at_k(relevant, ranked, k) for relevant, ranked in positive]
        result[str(k)] = {
            "hit": sum(hits) / len(hits) if hits else None,
            "recall": sum(recalls) / len(recalls) if recalls else None,
            "mrr": sum(rrs) / len(rrs) if rrs else None,
            "n": len(positive),
        }
    return result


def complementarity(rows: list[dict], known: dict[str, dict], labels: dict[str, str], depth: int) -> dict:
    groups = {"both": [], "dense_only": [], "bm25_only": [], "neither": []}
    for row in rows:
        gold = labels[str(row["claim_id"])]
        if gold not in {"SUPPORT", "CONTRADICT"}:
            continue
        relevant = {str(doc_id) for doc_id in known[str(row["claim_id"])].get("evidence", {})}
        dense = {item["doc_id"] for item in row["dense"][:depth]}
        bm25 = {item["doc_id"] for item in row["bm25"][:depth]}
        rrf = {item["doc_id"] for item in row["rrf"][:3]}
        dense_hit = len(relevant & dense) > 0
        bm25_hit = len(relevant & bm25) > 0
        rrf_hit3 = len(relevant & rrf) > 0
        if dense_hit and bm25_hit:
            name = "both"
        elif dense_hit:
            name = "dense_only"
        elif bm25_hit:
            name = "bm25_only"
        else:
            name = "neither"
        groups[name].append({"claim_id": str(row["claim_id"]), "rrf_top3_hit": rrf_hit3})
    summary = {}
    for name, items in groups.items():
        kept = sum(1 for item in items if item["rrf_top3_hit"])
        summary[name] = {
            "n": len(items),
            "rrf_kept_in_top3": kept,
            "rrf_kept_rate": kept / len(items) if items else None,
            "claim_ids": [item["claim_id"] for item in items],
        }
    summary["n_positive"] = sum(block["n"] for block in summary.values() if isinstance(block, dict) and "n" in block)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    config = load_yaml(ROOT / args.config)
    run_id = config["run_id"]
    run_dir = ROOT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    import yaml

    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    head = commit_hash(require_clean=args.final)
    claims = select_claims(config["split"])
    if args.limit:
        claims = claims[: args.limit]
    metadata = {
        "run_id": run_id,
        "lab": "lr3",
        "series": config["series"],
        "status": "running",
        "started_at": now(),
        "finished_at": None,
        "commit": head,
        "seed": config.get("seed", 0),
        "python": sys.version.split()[0],
        "packages": package_versions(
            ["numpy", "sentence-transformers", "torch", "mlflow", "transformers", "PyYAML"]
        ),
        "device": "cpu",
        "input_sha256": {
            "manifest": file_sha256(ROOT / "data" / "manifest.json"),
            "embeddings": file_sha256(ROOT / "data" / "index" / "embeddings.npy"),
            "passport": file_sha256(ROOT / "data" / "index" / "passport.json"),
        },
        "error": None,
    }
    write_json(run_dir / "metadata.json", metadata)

    dense = DenseRetriever()
    bm25 = build_corpus_index()
    reranker = CrossEncoderReranker()
    results_path = run_dir / "results.jsonl"
    done = {str(row["claim_id"]) for row in read_jsonl(results_path)}

    warmup_claim = load_claims("claims_train.jsonl")[0]
    dense.search(warmup_claim["claim"], 20)
    bm25.search(warmup_claim["claim"], 20)
    warmup_rrf = fuse(
        dense.search_lr2_style(warmup_claim["claim"], 20),
        bm25.search(warmup_claim["claim"], 20),
    )
    reranker.rerank(warmup_claim["claim"], warmup_rrf, dense.corpus)

    try:
        for claim in claims:
            if str(claim["id"]) in done:
                continue
            text = claim["claim"]
            t0 = time.perf_counter()
            dense_hits, _ = dense.search(text, 20)
            dense_time = time.perf_counter() - t0
            t1 = time.perf_counter()
            bm25_hits = bm25.search(text, 20)
            bm25_time = time.perf_counter() - t1
            t2 = time.perf_counter()
            rrf_hits = fuse(dense_hits, bm25_hits)
            rrf_time = time.perf_counter() - t2
            t3 = time.perf_counter()
            ce_hits = reranker.rerank(text, rrf_hits, dense.corpus)
            if reranker.device.type == "cuda":
                import torch

                torch.cuda.synchronize()
            ce_time = time.perf_counter() - t3
            before = {item["doc_id"] for item in rrf_hits}
            after = {item["doc_id"] for item in ce_hits}
            if before != after:
                raise SystemExit(f"CE изменил множество кандидатов у {claim['id']}")
            append_jsonl(
                results_path,
                {
                    "claim_id": claim["id"],
                    "dense": dense_hits,
                    "bm25": bm25_hits,
                    "rrf": rrf_hits,
                    "rrf_ce": ce_hits,
                    "times": {
                        "dense_s": dense_time,
                        "bm25_s": bm25_time,
                        "rrf_s": rrf_time,
                        "ce_s": ce_time,
                    },
                },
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
    known = claims_by_id()
    labels = labels_by_id()
    variants = ["dense", "bm25", "rrf", "rrf_ce"]
    metrics = {
        "n": len(rows),
        "retrieval": {name: retrieval_metrics(rows, known, labels, name) for name in variants},
        "complementarity_k3": complementarity(rows, known, labels, 3),
        "complementarity_k20": complementarity(rows, known, labels, 20),
        "timing": {
            name: median_range([row["times"][f"{key}_s"] for row in rows])
            for name, key in (("dense", "dense"), ("bm25", "bm25"), ("rrf", "rrf"), ("ce", "ce"))
        },
    }
    write_json(run_dir / "metrics.json", metrics)
    metadata["status"] = "completed"
    metadata["finished_at"] = now()
    write_json(run_dir / "metadata.json", metadata)
    setup_mlflow()
    with mlflow.start_run(run_name=run_id):
        mlflow.set_tags({"lab": "lr3", "series": config["series"], "commit": head})
        mlflow.log_params({"split": config["split"], "k_saved": 20})
        for name, block in metrics["retrieval"].items():
            if block["3"]["mrr"] is not None:
                mlflow.log_metric(f"mrr3_{name}", block["3"]["mrr"])
                mlflow.log_metric(f"recall3_{name}", block["3"]["recall"])
        mlflow.log_artifacts(str(run_dir))
    print(run_id, "completed")
    print(json.dumps({k: v["3"] for k, v in metrics["retrieval"].items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
