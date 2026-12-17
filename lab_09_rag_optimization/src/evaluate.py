"""evaluate.py — запуск экспериментов и расчёт метрик для ЛР9.

Шаги 3–7 методички:
    3. Размер фрагмента: 300, 600, 1200 (overlap=100, k=4)
    4. Перекрытие: 0, 100, 200 (chunk_size=600, k=4)
    5. top-k: 2, 4, 8 (chunk_size=600, overlap=100)
    6. Гибридный поиск vs dense (chunk_size=600, overlap=100, k=4)

Все конфигурации заданы в configs/experiments.json.
Метрики считаются на уровне doc_id (не chunk_id!), как требует методичка.

Запуск:
    python src/evaluate.py                 # все эксперименты
    python src/evaluate.py --experiment chunk_size  # один эксперимент
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from prepare_chunks import make_chunks, chunks_stats
from search import SearchEngine


def load_questions() -> list[dict]:
    p = ROOT / "data" / "questions.jsonl"
    out = []
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def metrics_for_question(retrieved: list[dict], gold_doc_ids: list[str]) -> dict:
    """Метрики на уровне doc_id: Hit@k, Recall@k, MRR."""
    if not gold_doc_ids:
        return {"hit_at_k": None, "recall_at_k": None, "mrr": None,
                "first_gold_rank": None, "n_unique_docs": len(set(r["doc_id"] for r in retrieved))}

    gold = set(gold_doc_ids)
    # Документные ID в top-k (без дублей, по первому появлению)
    seen_docs = []
    for r in retrieved:
        if r["doc_id"] not in seen_docs:
            seen_docs.append(r["doc_id"])

    found = gold.intersection(seen_docs)
    first_rank = next(
        (i + 1 for i, d in enumerate(seen_docs) if d in gold), None
    )
    return {
        "hit_at_k": int(bool(found)),
        "recall_at_k": round(len(found) / len(gold), 3),
        "mrr": round(1 / first_rank, 3) if first_rank else 0.0,
        "first_gold_rank": first_rank,
        "n_unique_docs": len(seen_docs),
    }


def run_config(chunk_size: int, overlap: int, k: int, mode: str,
               questions: list[dict], out_dir: Path) -> dict:
    """Прогнать одну конфигурацию на всех вопросах."""
    chunks = make_chunks(chunk_size, overlap)
    stats = chunks_stats(chunks)
    print(f"\nКонфигурация: chunk={chunk_size}, overlap={overlap}, k={k}, mode={mode}")
    print(f"  Фрагментов: {stats['n_chunks']} (среднее {stats['avg_chars']} симв.)")

    print(f"  Построение индекса ({mode})...")
    t0 = time.perf_counter()
    engine = SearchEngine(chunks, mode=mode)
    index_time = time.perf_counter() - t0

    runs = []
    for q in questions:
        retrieved = engine.retrieve(q["question"], k=k)
        m = metrics_for_question(retrieved, q.get("gold_doc_ids", []))
        context_chars = sum(len(r["text"]) for r in retrieved)
        runs.append({
            "question_id": q["id"],
            "question": q["question"],
            "answerable": q["answerable"],
            "gold_doc_ids": q.get("gold_doc_ids", []),
            "retrieved": [{"chunk_id": r["chunk_id"], "doc_id": r["doc_id"],
                           "score": r["score"], "rank": r["rank"]}
                          for r in retrieved],
            "metrics": m,
            "context_chars": context_chars,
        })

    # Сохранить сырые результаты
    out_dir.mkdir(parents=True, exist_ok=True)
    config_name = f"{chunk_size}_{overlap}_{mode}_k{k}"
    runs_path = out_dir / f"runs_{config_name}.jsonl"
    with runs_path.open("w", encoding="utf-8") as f:
        for r in runs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Агрегаты
    answerable = [r for r in runs if r["answerable"]]
    summary = {
        "config": config_name,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "k": k,
        "mode": mode,
        "n_chunks": stats["n_chunks"],
        "avg_chunk_chars": stats["avg_chars"],
        "index_time_s": round(index_time, 2),
        "n_questions": len(runs),
        "n_answerable": len(answerable),
        "hit_at_k": round(sum(r["metrics"]["hit_at_k"] for r in answerable) / len(answerable), 3)
                     if answerable else None,
        "recall_at_k": round(sum(r["metrics"]["recall_at_k"] for r in answerable) / len(answerable), 3)
                       if answerable else None,
        "mrr": round(sum(r["metrics"]["mrr"] for r in answerable) / len(answerable), 3)
               if answerable else None,
        "avg_context_chars": round(statistics.mean(r["context_chars"] for r in runs), 1),
        "avg_unique_docs": round(statistics.mean(r["metrics"]["n_unique_docs"] for r in runs), 2),
    }
    print(f"  Hit@{k}={summary['hit_at_k']}, Recall@{k}={summary['recall_at_k']}, "
          f"MRR={summary['mrr']}, контекст={summary['avg_context_chars']} симв.")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Эксперименты ЛР9")
    parser.add_argument("--experiment", choices=["all", "chunk_size", "overlap", "top_k", "hybrid"],
                        default="all")
    parser.add_argument("--out-dir", default=str(ROOT / "results"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = load_questions()
    print(f"Вопросов: {len(questions)} "
          f"(ответимых: {sum(1 for q in questions if q['answerable'])})")

    # Конфигурации экспериментов (Шаги 3–6 методички)
    configs = []
    if args.experiment in ("all", "chunk_size"):
        # Шаг 3: размер фрагмента, overlap=100, k=4, dense
        configs += [(300, 100, 4, "dense"),
                    (600, 100, 4, "dense"),  # базовая
                    (1200, 100, 4, "dense")]
    if args.experiment in ("all", "overlap"):
        # Шаг 4: перекрытие, chunk=600, k=4, dense
        configs += [(600, 0, 4, "dense"),
                    (600, 200, 4, "dense")]
        # (600, 100, 4, dense) уже есть из chunk_size
    if args.experiment in ("all", "top_k"):
        # Шаг 5: top-k, chunk=600, overlap=100, dense
        configs += [(600, 100, 2, "dense"),
                    (600, 100, 8, "dense")]
        # (600, 100, 4, dense) уже есть
    if args.experiment in ("all", "hybrid"):
        # Шаг 6: гибридный поиск, chunk=600, overlap=100, k=4
        configs += [(600, 100, 4, "hybrid")]

    # Уникальные конфигурации (могут быть дубли из-за (600,100,4,dense))
    seen = set()
    unique_configs = []
    for cfg in configs:
        if cfg not in seen:
            seen.add(cfg)
            unique_configs.append(cfg)

    # Базовая конфигурация должна быть первой
    if (600, 100, 4, "dense") in unique_configs:
        unique_configs.remove((600, 100, 4, "dense"))
    unique_configs.insert(0, (600, 100, 4, "dense"))

    print(f"\nКонфигураций к прогону: {len(unique_configs)}")
    for c in unique_configs:
        print(f"  - chunk={c[0]}, overlap={c[1]}, k={c[2]}, mode={c[3]}")

    # Прогнать все
    summaries = []
    for cfg in unique_configs:
        s = run_config(*cfg, questions=questions, out_dir=out_dir)
        summaries.append(s)

    # Сохранить общую сводку
    summary_path = out_dir / "summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        if summaries:
            w = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
            w.writeheader()
            w.writerows(summaries)
    print(f"\nСводка сохранена: {summary_path}")

    # Вывести таблицу
    print("\n" + "=" * 100)
    print("ИТОГОВАЯ ТАБЛИЦА ЭКСПЕРИМЕНТОВ")
    print("=" * 100)
    print(f"{'Конфигурация':<28} {'Hit@k':<8} {'Recall@k':<10} {'MRR':<8} {'Контекст':<10} {'Фрагм.':<8}")
    print("-" * 100)
    for s in summaries:
        print(f"{s['config']:<28} "
              f"{s['hit_at_k'] or '—':<8} "
              f"{s['recall_at_k'] or '—':<10} "
              f"{s['mrr'] or '—':<8} "
              f"{s['avg_context_chars']:<10} "
              f"{s['n_chunks']:<8}")
    print()
    return summaries


if __name__ == "__main__":
    main()
