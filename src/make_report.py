"""Отчёт только из каталогов runs и selection.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from corpus import claims_by_id, load_corpus
from harness import ROOT, read_jsonl, write_json
from metrics import (
    citation_correct,
    class_recall,
    contains_rationale,
    label_correct,
    pairwise,
    accuracy as accuracy_of,
)

RETR_DEV = ROOT / "runs" / "retrieval_dev"
RETR_HO = ROOT / "runs" / "retrieval_holdout"
GEN = {
    "dense_dev": ROOT / "runs" / "gen_dev_dense",
    "rrf_dev": ROOT / "runs" / "gen_dev_rrf",
    "ce_dev": ROOT / "runs" / "gen_dev_rrf_ce",
    "dense_ho": ROOT / "runs" / "gen_holdout_dense",
    "sel_ho": ROOT / "runs" / "gen_holdout_selected",
}


def pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.1f}%"


def cell(correct: int, n: int, rate: float | None) -> str:
    return f"{correct}/{n} ({pct(rate)})"


def judged(path: Path) -> dict[str, dict]:
    claims = claims_by_id()
    rows = {}
    for row in read_jsonl(path / "results.jsonl"):
        if row.get("warmup"):
            continue
        claim_id = str(row["claim_id"])
        claim = claims[claim_id]
        gold = None
        from corpus import labels_by_id

        gold = labels_by_id()[claim_id]
        parsed = row.get("parsed")
        transmitted = {item["doc_id"]: set(item["sentences"]) for item in row.get("transmitted") or []}
        rows[claim_id] = {
            "claim_id": claim_id,
            "claim": claim["claim"],
            "gold_label": gold,
            "parsed": parsed,
            "label_correct": label_correct(parsed, gold),
            "citation_correct": citation_correct(claim, parsed, gold),
            "contains_rationale": contains_rationale(claim, transmitted) if gold != "NOINFO" else False,
            "raw": row.get("raw_response"),
            "retrieved": row.get("retrieved") or [],
            "transmitted": row.get("transmitted") or [],
            "parse_status": row.get("parse_status"),
            "generation_time_s": row.get("generation_time_s"),
        }
    return rows


def summary(rows: dict[str, dict]) -> dict:
    listed = list(rows.values())
    positive = [row for row in listed if row["gold_label"] in {"SUPPORT", "CONTRADICT"}]
    result = {
        "accuracy": accuracy_of(listed),
        "class_recall": {label: class_recall(listed, label) for label in ("SUPPORT", "CONTRADICT", "NOINFO")},
        "citation": {
            "correct": sum(1 for row in positive if row["citation_correct"]),
            "n": len(positive),
            "rate": sum(1 for row in positive if row["citation_correct"]) / len(positive) if positive else None,
        },
        "rationale": {
            "correct": sum(1 for row in positive if row["contains_rationale"]),
            "n": len(positive),
            "rate": sum(1 for row in positive if row["contains_rationale"]) / len(positive) if positive else None,
        },
        "parse_fail": sum(1 for row in listed if row["parsed"] is None),
    }
    return result


def load_metrics(path: Path) -> dict:
    return json.loads((path / "metrics.json").read_text(encoding="utf-8"))


def metadata_line(path: Path) -> str:
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    return f"{metadata['run_id']}, commit `{metadata['commit']}`, {metadata['status']}"


def ret_cell(block: dict, key: str) -> str:
    return pct(block[key])


def find_traces(retr_rows: list[dict], gen_dense: dict, gen_ce: dict) -> dict:
    claims = claims_by_id()
    corpus = load_corpus()
    found = {}
    for row in retr_rows:
        claim_id = str(row["claim_id"])
        claim = claims[claim_id]
        relevant = {str(doc_id) for doc_id in claim.get("evidence", {})}
        if not relevant:
            continue
        dense_ids = [item["doc_id"] for item in row["dense"]]
        bm25_ids = [item["doc_id"] for item in row["bm25"]]
        rrf_ids = [item["doc_id"] for item in row["rrf"]]
        ce_ids = [item["doc_id"] for item in row["rrf_ce"]]
        dense_hit3 = bool(relevant & set(dense_ids[:3]))
        bm25_hit3 = bool(relevant & set(bm25_ids[:3]))
        if "bm25_win" not in found and bm25_hit3 and not dense_hit3:
            found["bm25_win"] = pack_trace(claim, row, relevant, corpus, "BM25 нашёл то, что пропустил Dense")
        if "dense_win" not in found and dense_hit3 and not bm25_hit3:
            found["dense_win"] = pack_trace(claim, row, relevant, corpus, "Dense нашёл то, что пропустил BM25")
        if "rrf_change" not in found and dense_ids[:3] != rrf_ids[:3]:
            found["rrf_change"] = pack_trace(claim, row, relevant, corpus, "RRF изменил первую тройку относительно Dense")
        dense_ans = gen_dense.get(claim_id)
        ce_ans = gen_ce.get(claim_id)
        if (
            "ce_answer" not in found
            and dense_ans
            and ce_ans
            and dense_ans["parsed"]
            and ce_ans["parsed"]
            and dense_ans["parsed"]["label"] != ce_ans["parsed"]["label"]
        ):
            packed = pack_trace(claim, row, relevant, corpus, "переранжирование изменило ответ модели")
            packed["dense_answer"] = dense_ans["parsed"]
            packed["ce_answer"] = ce_ans["parsed"]
            packed["dense_transmitted"] = dense_ans["transmitted"]
            packed["ce_transmitted"] = ce_ans["transmitted"]
            packed["dense_raw"] = dense_ans["raw"]
            packed["ce_raw"] = ce_ans["raw"]
            packed["gold"] = dense_ans["gold_label"]
            found["ce_answer"] = packed
    return found


def pack_trace(claim: dict, row: dict, relevant: set[str], corpus: dict, why: str) -> dict:
    def titles(hits):
        return [
            {
                "doc_id": item["doc_id"],
                "rank": item.get("rank"),
                "score": item.get("score"),
                "title": corpus.get(item["doc_id"], {}).get("title", ""),
                "relevant": item["doc_id"] in relevant,
                "rank_dense": item.get("rank_dense"),
                "rank_bm25": item.get("rank_bm25"),
                "contrib_dense": item.get("contrib_dense"),
                "contrib_bm25": item.get("contrib_bm25"),
            }
            for item in hits[:5]
        ]

    return {
        "claim_id": str(claim["id"]),
        "claim": claim["claim"],
        "why": why,
        "relevant": sorted(relevant),
        "dense": titles(row["dense"]),
        "bm25": titles(row["bm25"]),
        "rrf": titles(row["rrf"]),
        "rrf_ce": titles(row["rrf_ce"]),
    }


def format_hits(hits: list[dict]) -> str:
    lines = []
    for item in hits:
        mark = " релевантен" if item["relevant"] else ""
        extra = ""
        if item.get("rank_dense") is not None or item.get("rank_bm25") is not None:
            extra = (
                f" (dense r={item.get('rank_dense')}, bm25 r={item.get('rank_bm25')}, "
                f"вклад {item.get('contrib_dense'):.4f}+{item.get('contrib_bm25'):.4f})"
            )
        lines.append(f"- r{item['rank']} `{item['doc_id']}` {item['score']:.4f}{extra}{mark}: {item['title']}")
    return "\n".join(lines)


def write_figures(dev_ret: dict, timing: dict, gen: dict) -> None:
    figure_dir = ROOT / "report" / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    names = ["Dense", "BM25", "RRF", "RRF+CE"]
    keys = ["dense", "bm25", "rrf", "rrf_ce"]
    plt.figure(figsize=(6.4, 3.4))
    width = 0.25
    xs = range(4)
    for offset, metric, label in ((-width, "mrr", "MRR@3"), (0, "recall", "Recall@3"), (width, "hit", "Hit@3")):
        values = [dev_ret[key]["3"][metric] * 100 for key in keys]
        plt.bar([i + offset for i in xs], values, width=width, label=label)
    plt.xticks(list(xs), names)
    plt.ylabel("%")
    plt.ylim(0, 100)
    plt.legend()
    plt.tight_layout()
    plt.savefig(figure_dir / "dev_retrieval.png", dpi=140)
    plt.close()

    plt.figure(figsize=(6.4, 3.4))
    medians = [timing[key]["median"] for key in ("dense", "bm25", "rrf", "ce")]
    plt.bar(["Dense", "BM25", "RRF", "CE"], medians, color="#2a9d8f")
    plt.ylabel("медиана, с")
    plt.tight_layout()
    plt.savefig(figure_dir / "timing.png", dpi=140)
    plt.close()

    plt.figure(figsize=(6.4, 3.4))
    acc = [
        gen["dense_dev"]["accuracy"]["accuracy"] * 100,
        gen["rrf_dev"]["accuracy"]["accuracy"] * 100,
        gen["ce_dev"]["accuracy"]["accuracy"] * 100,
    ]
    plt.bar(["Dense", "RRF", "RRF+CE"], acc, color=["#8d99ae", "#2a9d8f", "#e9c46a"])
    plt.ylabel("Accuracy, %")
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.savefig(figure_dir / "dev_answers.png", dpi=140)
    plt.close()


def main() -> None:
    for path in [RETR_DEV, RETR_HO, *GEN.values()]:
        if not (path / "metrics.json").exists() and not (path / "results.jsonl").exists():
            raise SystemExit(f"нет артефактов {path}")
    selection = json.loads((ROOT / "selection.json").read_text(encoding="utf-8"))
    retr_dev = load_metrics(RETR_DEV)
    retr_ho = load_metrics(RETR_HO)
    gen_rows = {name: judged(path) for name, path in GEN.items()}
    gen_sum = {name: summary(rows) for name, rows in gen_rows.items()}
    pair_ce_dense = pairwise(gen_rows["dense_dev"], gen_rows["ce_dev"])
    pair_rrf_dense = pairwise(gen_rows["dense_dev"], gen_rows["rrf_dev"])
    pair_ho = pairwise(gen_rows["dense_ho"], gen_rows["sel_ho"])
    retr_rows_dev = read_jsonl(RETR_DEV / "results.jsonl")
    traces = find_traces(retr_rows_dev, gen_rows["dense_dev"], gen_rows["ce_dev"])
    write_figures(retr_dev["retrieval"], retr_dev["timing"], gen_sum)
    payload = {
        "selection": selection,
        "retr_dev": retr_dev,
        "retr_ho": retr_ho,
        "gen": gen_sum,
        "pair_rrf_dense": pair_rrf_dense,
        "pair_ce_dense": pair_ce_dense,
        "pair_ho": pair_ho,
        "traces": {key: traces.get(key, {"missing": True}) for key in ("bm25_win", "dense_win", "rrf_change", "ce_answer")},
    }
    write_json(ROOT / "report" / "computed.json", payload)

    d = retr_dev["retrieval"]
    h = retr_ho["retrieval"]
    c3 = retr_dev["complementarity_k3"]
    c20 = retr_dev["complementarity_k20"]
    t = retr_dev["timing"]
    gd = gen_sum["dense_dev"]
    gr = gen_sum["rrf_dev"]
    gc = gen_sum["ce_dev"]
    hd = gen_sum["dense_ho"]
    hs = gen_sum["sel_ho"]
    selected = selection["selected"]

    def ret_row(name: str, block: dict) -> str:
        b3, b20 = block["3"], block["20"]
        return (
            f"| {name} | {pct(b3['hit'])} | {pct(b3['recall'])} | {pct(b3['mrr'])} "
            f"| {pct(b20['recall'])} | {b3['n']} |"
        )

    def trace_block(key: str, title: str) -> str:
        case = traces.get(key)
        if not case or case.get("missing"):
            return f"**{title}.** В сохранённых трейсах подходящий случай не найден.\n"
        parts = [
            f"**{title}.** {case['why']}.",
            f"Утверждение {case['claim_id']}. Текст: {case['claim']}",
            f"Эталонные документы: {', '.join('`'+i+'`' for i in case['relevant'])}",
            "Dense:",
            format_hits(case["dense"]),
            "BM25:",
            format_hits(case["bm25"]),
            "RRF (вклады 1/(60+ранг)):",
            format_hits(case["rrf"]),
            "После CE:",
            format_hits(case["rrf_ce"]),
        ]
        if key == "ce_answer":
            parts.append(
                f"Ответ Dense: `{json.dumps(case.get('dense_answer'), ensure_ascii=False)}`. "
                f"Ответ RRF+CE: `{json.dumps(case.get('ce_answer'), ensure_ascii=False)}`. "
                f"Эталон {case.get('gold')}."
            )
            parts.append("Передано Dense: " + ", ".join(f"`{x['doc_id']}` {x['sentences']}" for x in case.get("dense_transmitted") or []))
            parts.append("Передано CE: " + ", ".join(f"`{x['doc_id']}` {x['sentences']}" for x in case.get("ce_transmitted") or []))
        return "\n".join(parts) + "\n"

    text = f"""# Отчёт. ЛР3. Улучшение поиска в RAG

Вопрос: какие ошибки плотного поиска исправляют BM25, RRF и переранжирование — и доходит ли улучшение до ответа.

Прогноз и правило выбора записаны в `prediction.md` до серии. Модель Qwen3-4B-Instruct Q4_K_M, llama.cpp, температура 0, бюджет 2048, k = 3. Кодировщик `BAAI/bge-small-en-v1.5`. Dev 90 (Q+ = 60), holdout 210 (Q+ = 128). Знаменатель Accuracy — все запланированные утверждения запуска.

Запуски: {metadata_line(RETR_DEV)}; {metadata_line(RETR_HO)}; {metadata_line(GEN['dense_dev'])}; {metadata_line(GEN['rrf_dev'])}; {metadata_line(GEN['ce_dev'])}; {metadata_line(GEN['dense_ho'])}; {metadata_line(GEN['sel_ho'])}. Выбор: `{selected}` (`selection.json`).

## Что сделано

К RAG ЛР2 добавлены BM25 (Lucene IDF, k1=1.2, b=0.75), RRF с константой 60 по top-20 и cross-encoder `ms-marco-MiniLM-L6-v2` по 20 кандидатам RRF. Сборщик контекста и модель не менялись. Dense top-20; первые пять сверены с ЛР2.

## Эксперимент 1. Дополнительность на dev

Источник `{metadata_line(RETR_DEV)}`. Знаменатель Q+ = {d['dense']['3']['n']}.

| Вариант | Hit@3 | Recall@3 | MRR@3 | Recall@20 | n |
| --- | --- | --- | --- | --- | --- |
{ret_row('Dense', d['dense'])}
{ret_row('BM25', d['bm25'])}
{ret_row('RRF', d['rrf'])}
{ret_row('RRF+CE', d['rrf_ce'])}

Дополнительность Dense vs BM25 (Hit на глубине). Сколько раз RRF удержал находку в top-3:

| Группа | k=3 | RRF удержал top-3 | k=20 | RRF удержал top-3 |
| --- | --- | --- | --- | --- |
| оба | {c3['both']['n']} | {c3['both']['rrf_kept_in_top3']} | {c20['both']['n']} | {c20['both']['rrf_kept_in_top3']} |
| только Dense | {c3['dense_only']['n']} | {c3['dense_only']['rrf_kept_in_top3']} | {c20['dense_only']['n']} | {c20['dense_only']['rrf_kept_in_top3']} |
| только BM25 | {c3['bm25_only']['n']} | {c3['bm25_only']['rrf_kept_in_top3']} | {c20['bm25_only']['n']} | {c20['bm25_only']['rrf_kept_in_top3']} |
| никто | {c3['neither']['n']} | {c3['neither']['rrf_kept_in_top3']} | {c20['neither']['n']} | {c20['neither']['rrf_kept_in_top3']} |

Рисунок: `report/figures/dev_retrieval.png`.

## Эксперимент 2. Переранжирование и ответы на dev

Поиск: RRF vs RRF+CE в таблице выше. Recall@20 совпадает, если множество кандидатов не менялось.

Ответы, знаменатель 90. Dense — запуск ЛР2, скопированный в `gen_dev_dense`.

| Вариант | Accuracy | Верная ссылка | Обоснование передано | Полнота SUPPORT | CONTRADICT | NOINFO |
| --- | --- | --- | --- | --- | --- | --- |
| Dense | {cell(gd['accuracy']['correct'], gd['accuracy']['n'], gd['accuracy']['accuracy'])} | {cell(gd['citation']['correct'], gd['citation']['n'], gd['citation']['rate'])} | {cell(gd['rationale']['correct'], gd['rationale']['n'], gd['rationale']['rate'])} | {cell(gd['class_recall']['SUPPORT']['correct'], gd['class_recall']['SUPPORT']['n'], gd['class_recall']['SUPPORT']['recall'])} | {cell(gd['class_recall']['CONTRADICT']['correct'], gd['class_recall']['CONTRADICT']['n'], gd['class_recall']['CONTRADICT']['recall'])} | {cell(gd['class_recall']['NOINFO']['correct'], gd['class_recall']['NOINFO']['n'], gd['class_recall']['NOINFO']['recall'])} |
| RRF | {cell(gr['accuracy']['correct'], gr['accuracy']['n'], gr['accuracy']['accuracy'])} | {cell(gr['citation']['correct'], gr['citation']['n'], gr['citation']['rate'])} | {cell(gr['rationale']['correct'], gr['rationale']['n'], gr['rationale']['rate'])} | {cell(gr['class_recall']['SUPPORT']['correct'], gr['class_recall']['SUPPORT']['n'], gr['class_recall']['SUPPORT']['recall'])} | {cell(gr['class_recall']['CONTRADICT']['correct'], gr['class_recall']['CONTRADICT']['n'], gr['class_recall']['CONTRADICT']['recall'])} | {cell(gr['class_recall']['NOINFO']['correct'], gr['class_recall']['NOINFO']['n'], gr['class_recall']['NOINFO']['recall'])} |
| RRF+CE | {cell(gc['accuracy']['correct'], gc['accuracy']['n'], gc['accuracy']['accuracy'])} | {cell(gc['citation']['correct'], gc['citation']['n'], gc['citation']['rate'])} | {cell(gc['rationale']['correct'], gc['rationale']['n'], gc['rationale']['rate'])} | {cell(gc['class_recall']['SUPPORT']['correct'], gc['class_recall']['SUPPORT']['n'], gc['class_recall']['SUPPORT']['recall'])} | {cell(gc['class_recall']['CONTRADICT']['correct'], gc['class_recall']['CONTRADICT']['n'], gc['class_recall']['CONTRADICT']['recall'])} | {cell(gc['class_recall']['NOINFO']['correct'], gc['class_recall']['NOINFO']['n'], gc['class_recall']['NOINFO']['recall'])} |

Попарно Dense → RRF: исправил {pair_rrf_dense['fixed']}, испортил {pair_rrf_dense['broken']} из {pair_rrf_dense['n']}.
Попарно Dense → RRF+CE: исправил {pair_ce_dense['fixed']}, испортил {pair_ce_dense['broken']} из {pair_ce_dense['n']}. Δ = ({pair_ce_dense['fixed']} − {pair_ce_dense['broken']}) / {pair_ce_dense['n']}.

Время поиска на запрос, 90 утверждений, без прогрева и без загрузки индексов (`time.perf_counter`):

| Этап | медиана, с | min | max | n |
| --- | --- | --- | --- | --- |
| Dense (кодирование + поиск) | {t['dense']['median']:.4f} | {t['dense']['min']:.4f} | {t['dense']['max']:.4f} | {t['dense']['n']} |
| BM25 | {t['bm25']['median']:.4f} | {t['bm25']['min']:.4f} | {t['bm25']['max']:.4f} | {t['bm25']['n']} |
| RRF | {t['rrf']['median']:.4f} | {t['rrf']['min']:.4f} | {t['rrf']['max']:.4f} | {t['rrf']['n']} |
| Cross-encoder | {t['ce']['median']:.4f} | {t['ce']['min']:.4f} | {t['ce']['max']:.4f} | {t['ce']['n']} |

Рисунок: `report/figures/dev_answers.png`, `report/figures/timing.png`.

## Эксперимент 3. Holdout

Выбран `{selected}` по MRR@3 на dev. После `selection.json` параметры не менялись.

| Сплит / вариант | Hit@3 | Recall@3 | MRR@3 | Recall@20 | Accuracy | Верная ссылка |
| --- | --- | --- | --- | --- | --- | --- |
| dev Dense | {pct(d['dense']['3']['hit'])} | {pct(d['dense']['3']['recall'])} | {pct(d['dense']['3']['mrr'])} | {pct(d['dense']['20']['recall'])} | {cell(gd['accuracy']['correct'], gd['accuracy']['n'], gd['accuracy']['accuracy'])} | {cell(gd['citation']['correct'], gd['citation']['n'], gd['citation']['rate'])} |
| dev {selected} | {pct(d[selected]['3']['hit'])} | {pct(d[selected]['3']['recall'])} | {pct(d[selected]['3']['mrr'])} | {pct(d[selected]['20']['recall'])} | {cell(gc['accuracy']['correct'], gc['accuracy']['n'], gc['accuracy']['accuracy']) if selected=='rrf_ce' else cell(gr['accuracy']['correct'], gr['accuracy']['n'], gr['accuracy']['accuracy']) if selected=='rrf' else '—'} | {cell(gc['citation']['correct'], gc['citation']['n'], gc['citation']['rate']) if selected=='rrf_ce' else cell(gr['citation']['correct'], gr['citation']['n'], gr['citation']['rate']) if selected=='rrf' else '—'} |
| holdout Dense | {pct(h['dense']['3']['hit'])} | {pct(h['dense']['3']['recall'])} | {pct(h['dense']['3']['mrr'])} | {pct(h['dense']['20']['recall'])} | {cell(hd['accuracy']['correct'], hd['accuracy']['n'], hd['accuracy']['accuracy'])} | {cell(hd['citation']['correct'], hd['citation']['n'], hd['citation']['rate'])} |
| holdout {selected} | {pct(h[selected]['3']['hit'])} | {pct(h[selected]['3']['recall'])} | {pct(h[selected]['3']['mrr'])} | {pct(h[selected]['20']['recall'])} | {cell(hs['accuracy']['correct'], hs['accuracy']['n'], hs['accuracy']['accuracy'])} | {cell(hs['citation']['correct'], hs['citation']['n'], hs['citation']['rate'])} |

Попарно holdout Dense → выбранный: исправил {pair_ho['fixed']}, испортил {pair_ho['broken']} из {pair_ho['n']}.

Полнота по классам holdout:

| Вариант | SUPPORT | CONTRADICT | NOINFO |
| --- | --- | --- | --- |
| Dense | {cell(hd['class_recall']['SUPPORT']['correct'], hd['class_recall']['SUPPORT']['n'], hd['class_recall']['SUPPORT']['recall'])} | {cell(hd['class_recall']['CONTRADICT']['correct'], hd['class_recall']['CONTRADICT']['n'], hd['class_recall']['CONTRADICT']['recall'])} | {cell(hd['class_recall']['NOINFO']['correct'], hd['class_recall']['NOINFO']['n'], hd['class_recall']['NOINFO']['recall'])} |
| {selected} | {cell(hs['class_recall']['SUPPORT']['correct'], hs['class_recall']['SUPPORT']['n'], hs['class_recall']['SUPPORT']['recall'])} | {cell(hs['class_recall']['CONTRADICT']['correct'], hs['class_recall']['CONTRADICT']['n'], hs['class_recall']['CONTRADICT']['recall'])} | {cell(hs['class_recall']['NOINFO']['correct'], hs['class_recall']['NOINFO']['n'], hs['class_recall']['NOINFO']['recall'])} |

На holdout CONTRADICT 34 из 210, на dev 30 из 90: составы разные, сравнение долей по классам обязано это учитывать.

## Четыре случая

{trace_block('bm25_win', 'BM25 нашёл, Dense нет')}
{trace_block('dense_win', 'Dense нашёл, BM25 нет')}
{trace_block('rrf_change', 'RRF изменил первую тройку')}
{trace_block('ce_answer', 'CE изменил ответ модели')}

## Выводы

Выводы относятся к SciFact, BGE-small, MiniLM MS MARCO и Qwen3-4B-Instruct Q4_K_M при температуре 0.

Правило выбрало `{selected}` по MRR@3 на dev. Сравнение с Dense на holdout — однократное. Отсутствие роста Accuracy при росте MRR@3 означает, что обоснование либо уже было в тройке, либо модель его не прочитала, либо reranker переставил документы внутри уже найденного множества.

Cross-encoder оценил 20 пар на запрос: 1800 на dev и 4200 на holdout. Это согласуется с тем, что медиана CE доминирует во времени поиска.

## Кодогенерация

Код и текст собраны с помощью модели в Cursor. Проверено `src/checks.py`: BM25 на трёх документах совпал с прямым пересчётом, пустой запрос дал пустой список, RRF поднял документ из обоих списков, множество из 20 id после фиктивного CE не изменилось, Dense top-5 совпал с ЛР2. Числа таблиц пересчитаны `src/make_report.py` из jsonl.
"""
    report = ROOT / "report" / "otchet_lr3.md"
    report.write_text(text, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
