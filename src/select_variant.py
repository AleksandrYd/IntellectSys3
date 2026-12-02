"""Правило выбора: max MRR@3, затем Recall@3, затем более простой вариант. Только BM25, RRF, RRF+CE."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness import ROOT, commit_hash, file_sha256, write_json

ORDER = ("bm25", "rrf", "rrf_ce")
SIMPLE = {"bm25": 0, "rrf": 1, "rrf_ce": 2}


def choose(metrics: dict) -> dict:
    retrieval = metrics["retrieval"]
    scored = []
    for name in ORDER:
        block = retrieval[name]["3"]
        scored.append((block["mrr"], block["recall"], -SIMPLE[name], name, block))
    scored.sort(reverse=True)
    winner = scored[0][3]
    return {
        "rule": (
            "Из BM25, RRF и RRF+CE берётся наибольший MRR@3 на Q+ dev; "
            "при равенстве — наибольший Recall@3; затем более простой вариант "
            "(BM25 проще RRF, RRF проще RRF+CE). Dense в выбор не входит."
        ),
        "selected": winner,
        "candidates": {
            name: {
                "mrr@3": retrieval[name]["3"]["mrr"],
                "recall@3": retrieval[name]["3"]["recall"],
                "hit@3": retrieval[name]["3"]["hit"],
                "n": retrieval[name]["3"]["n"],
            }
            for name in ORDER
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-run", default="retrieval_dev")
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    run_dir = ROOT / "runs" / args.retrieval_run
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    config_text = (run_dir / "config.yaml").read_text(encoding="utf-8")
    payload = choose(metrics)
    payload["dev_run_id"] = args.retrieval_run
    payload["commit"] = commit_hash(require_clean=args.final)
    payload["config_sha256"] = hashlib.sha256(config_text.encode("utf-8")).hexdigest()
    payload["metrics_sha256"] = file_sha256(run_dir / "metrics.json")
    payload["dev_retrieval"] = metrics["retrieval"]
    write_json(ROOT / "selection.json", payload)
    print(json.dumps({"selected": payload["selected"], "candidates": payload["candidates"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
