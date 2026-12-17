"""prepare_chunks.py — разбиение документов с разными chunk_size и overlap.

Шаг 3–4 ЛР9: исследуем влияние размера фрагмента (300/600/1200)
и перекрытия (0/100/200) на качество поиска.

Использование:
    from prepare_chunks import make_chunks
    chunks = make_chunks(chunk_size=600, overlap=100)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

# Используем ingest из ЛР8 (там уже реализован split_text с границами по словам)
from ingest import load_corpus, chunk_corpus


def make_chunks(chunk_size: int = 600, overlap: int = 100) -> list[dict]:
    """Создать фрагменты с заданными параметрами разбиения."""
    docs = load_corpus(ROOT / "data" / "corpus.jsonl")
    return chunk_corpus(docs, chunk_size=chunk_size, overlap=overlap)


def chunks_stats(chunks: list[dict]) -> dict:
    """Базовая статистика по набору фрагментов."""
    lengths = [len(c["text"]) for c in chunks]
    doc_ids = set(c["doc_id"] for c in chunks)
    import statistics
    return {
        "n_chunks": len(chunks),
        "n_docs": len(doc_ids),
        "avg_chars": round(statistics.mean(lengths), 1) if lengths else 0,
        "median_chars": statistics.median(lengths) if lengths else 0,
        "min_chars": min(lengths) if lengths else 0,
        "max_chars": max(lengths) if lengths else 0,
    }


if __name__ == "__main__":
    # Демонстрация: сравнить разную разметку
    print("Сравнение разбиений:")
    print(f"{'chunk_size':<12} {'overlap':<8} {'n_chunks':<10} {'avg':<8} {'median':<8}")
    print("-" * 50)
    for size, overlap in [(300, 100), (600, 100), (1200, 100),
                          (600, 0), (600, 200)]:
        chunks = make_chunks(size, overlap)
        s = chunks_stats(chunks)
        print(f"{size:<12} {overlap:<8} {s['n_chunks']:<10} "
              f"{s['avg_chars']:<8} {s['median_chars']:<8}")
