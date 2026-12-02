"""Последовательные итоговые запуски генерации: 180 на dev и 420 на holdout."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
CONFIGS = [
    "configs/gen_dev_rrf.yaml",
    "configs/gen_dev_rrf_ce.yaml",
    "configs/gen_holdout_dense.yaml",
    "configs/gen_holdout_selected.yaml",
]


def main() -> None:
    for config in CONFIGS:
        print("START", config, flush=True)
        completed = subprocess.run(
            [PYTHON, str(ROOT / "src" / "run_generate.py"), "--config", config, "--final"],
            cwd=ROOT,
        )
        if completed.returncode != 0:
            raise SystemExit(f"упал {config} с кодом {completed.returncode}")
        print("DONE", config, flush=True)


if __name__ == "__main__":
    main()
