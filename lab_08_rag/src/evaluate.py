"""evaluate.py — оценка качества поиска и генерации.

Запускает RAG-конвейер на контрольном наборе вопросов и сохраняет
результаты в results/runs.jsonl и results/summary.csv.

Метрики поиска:
    Recall@k   — доля вопросов, для которых эталонный документ в top-k
    MRR        — среднее обратное ранга первого релевантного
    Hit@k      — есть ли хотя бы один эталон в top-k

Метрики генерации (экспертная оценка вручную, шаблон в manual_review.csv):
    Корректность, Полнота, Опора на контекст, Цитирование, Отказ — 0..2

Запуск:
    python src/evaluate.py                    # прогон на всех вопросах
    python src/evaluate.py --k 2 --k 4 --k 8  # эксперимент с top-k (ЛР9)
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ingest import load_corpus, chunk_corpus
from rag import rag_answer


def load_questions(path: str | Path = None) -> list[dict]:
    p = path or (ROOT / "data" / "questions.jsonl")
    out = []
    with Path(p).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def evaluate_retrieval(retrieved: list[dict], gold_doc_ids: list[str]) -> dict:
    """Посчитать Recall@k, MRR, Hit@k для одного вопроса."""
    if not gold_doc_ids:
        return {"hit_at_k": None, "recall_at_k": None, "mrr": None,
                "first_gold_rank": None}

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
    }


def run_evaluation(k: int = 4,
                   chunk_size: int = 600,
                   overlap: int = 100,
                   out_dir: str | Path = None) -> dict:
    """Прогнать RAG на всех вопросах, сохранить runs.jsonl, вернуть сводку."""
    out_dir = Path(out_dir or (ROOT / "results"))
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Загрузка корпуса...")
    docs = load_corpus()
    chunks = chunk_corpus(docs, chunk_size=chunk_size, overlap=overlap)
    print(f"Документов: {len(docs)}, фрагментов: {len(chunks)}")

    questions = load_questions()
    print(f"Вопросов: {len(questions)} (ответимых: "
          f"{sum(1 for q in questions if q['answerable'])})")

    runs = []
    for i, q in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] {q['id']}: {q['question'][:60]}...", end=" ", flush=True)
        result = rag_answer(q["question"], chunks, k=k)
        retr_metrics = evaluate_retrieval(result["retrieved"], q.get("gold_doc_ids", []))

        run = {
            "question_id": q["id"],
            "question": q["question"],
            "answerable": q["answerable"],
            "gold_doc_ids": q.get("gold_doc_ids", []),
            "k": k,
            "retrieved": [{"chunk_id": r["chunk_id"], "doc_id": r["doc_id"],
                           "source": r["source"], "page": r.get("page", ""),
                           "score": r["score"], "rank": r["rank"]}
                          for r in result["retrieved"]],
            "retrieval": retr_metrics,
            "answer": result["answer"],
            "latency_s": result["latency_s"],
            "prompt_tokens": result["prompt_tokens"],
            "completion_tokens": result["completion_tokens"],
            "error": result["error"],
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        runs.append(run)
        # Сохранять после каждого вопроса — не терять прогресс при сбое
        with (out_dir / "runs.jsonl").open("w", encoding="utf-8") as f:
            for r in runs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        if retr_metrics["hit_at_k"] is not None:
            print(f"hit={retr_metrics['hit_at_k']} recall={retr_metrics['recall_at_k']} "
                  f"latency={result['latency_s']}с")
        else:
            print(f"неответимый, latency={result['latency_s']}с")

    # Сводка по ответимым
    answerable = [r for r in runs if r["answerable"]]
    not_answerable = [r for r in runs if not r["answerable"]]

    summary = {
        "k": k,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "n_questions": len(runs),
        "n_answerable": len(answerable),
        "n_not_answerable": len(not_answerable),
        "hit_at_k": (sum(r["retrieval"]["hit_at_k"] for r in answerable) / len(answerable)
                     if answerable else None),
        "recall_at_k": (sum(r["retrieval"]["recall_at_k"] for r in answerable) / len(answerable)
                        if answerable else None),
        "mrr": (sum(r["retrieval"]["mrr"] for r in answerable) / len(answerable)
                if answerable else None),
        "avg_latency_s": round(sum(r["latency_s"] for r in runs) / len(runs), 3)
                         if runs else None,
        "errors": sum(1 for r in runs if r["error"]),
    }
    # Корректные отказы: доля неответимых, где модель сказала «недостаточно информации»
    if not_answerable:
        refusal_keywords = ["недостаточно информации", "не предоставлен",
                            "нет данных", "не хватает"]
        correct_refusals = sum(
            1 for r in not_answerable
            if any(kw in r["answer"].lower() for kw in refusal_keywords)
            or "В предоставленных источниках" in r["answer"]
        )
        summary["correct_refusal_pct"] = round(correct_refusals / len(not_answerable) * 100, 1)
    else:
        summary["correct_refusal_pct"] = None

    # Сохранить summary.csv
    with (out_dir / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["k", "chunk_size", "overlap", "n_questions",
                    "n_answerable", "hit_at_k", "recall_at_k", "mrr",
                    "avg_latency_s", "correct_refusal_pct", "errors"])
        w.writerow([summary["k"], summary["chunk_size"], summary["overlap"],
                    summary["n_questions"], summary["n_answerable"],
                    summary["hit_at_k"], summary["recall_at_k"], summary["mrr"],
                    summary["avg_latency_s"], summary["correct_refusal_pct"],
                    summary["errors"]])

    print("\n" + "=" * 70)
    print("СВОДКА")
    print("=" * 70)
    for k_, v in summary.items():
        print(f"  {k_}: {v}")
    print(f"\nРезультаты: {out_dir / 'runs.jsonl'}")
    print(f"Сводка:     {out_dir / 'summary.csv'}")

    return summary


def make_manual_review_template(runs_path: str | Path, out_path: str | Path):
    """Создать шаблон CSV для ручной оценки ответов модели."""
    runs_path = Path(runs_path)
    out_path = Path(out_path)
    fields = ["question_id", "question", "answer",
              "correctness_0_2", "completeness_0_2",
              "groundedness_0_2", "citation_0_2", "refusal_0_2",
              "total_8", "comment"]
    with runs_path.open(encoding="utf-8") as fin, \
         out_path.open("w", encoding="utf-8", newline="") as fout:
        w = csv.DictWriter(fout, fieldnames=fields)
        w.writeheader()
        for line in fin:
            r = json.loads(line)
            w.writerow({
                "question_id": r["question_id"],
                "question": r["question"],
                "answer": r["answer"][:500],  # обрезаем для удобства
                "correctness_0_2": "",
                "completeness_0_2": "",
                "groundedness_0_2": "",
                "citation_0_2": "",
                "refusal_0_2": "",
                "total_8": "",
                "comment": "",
            })
    print(f"Шаблон ручной оценки: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Оценка RAG (ЛР8)")
    parser.add_argument("--k", type=int, nargs="+", default=[4],
                        help="Значения top-k (можно несколько: --k 2 4 8)")
    parser.add_argument("--chunk-size", type=int, default=600)
    parser.add_argument("--overlap", type=int, default=100)
    parser.add_argument("--manual-template", action="store_true",
                        help="Только создать шаблон ручной оценки из runs.jsonl")
    args = parser.parse_args()

    if args.manual_template:
        make_manual_review_template(
            ROOT / "results" / "runs.jsonl",
            ROOT / "results" / "manual_review.csv",
        )
        return

    for k in args.k:
        out_subdir = ROOT / "results" / f"k{k}"
        out_subdir.mkdir(parents=True, exist_ok=True)
        print(f"\n{'='*70}\nПрогон с k={k}, chunk={args.chunk_size}, overlap={args.overlap}\n{'='*70}")
        run_evaluation(k=k, chunk_size=args.chunk_size,
                       overlap=args.overlap, out_dir=out_subdir)
        # Шаблон ручной оценки для этого k
        make_manual_review_template(
            out_subdir / "runs.jsonl",
            out_subdir / "manual_review.csv",
        )


if __name__ == "__main__":
    main()
