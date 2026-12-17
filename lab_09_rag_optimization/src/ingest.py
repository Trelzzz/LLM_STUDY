"""ingest.py — подготовка документов и фрагментов из corpus.jsonl.

Разбивает документы на фрагменты заданного размера с перекрытием.
Каждый фрагмент получает уникальный chunk_id и сохраняет метаданные источника.

Использование:
    from ingest import load_corpus, chunk_corpus
    chunks = chunk_corpus(load_corpus("data/corpus.jsonl"),
                          chunk_size=600, overlap=100)
"""
import json
from pathlib import Path
from typing import Iterable


def read_jsonl(path: str | Path) -> list[dict]:
    """Прочитать JSONL-файл: одна запись на строку."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Файл не найден: {p}")
    out = []
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def load_corpus(path: str | Path = "data/corpus.jsonl") -> list[dict]:
    """Загрузить корпус документов. Каждый документ:
        doc_id, title, source, page, access_group, text
    """
    return read_jsonl(path)


def split_text(text: str, chunk_size: int = 600, overlap: int = 100) -> list[str]:
    """Разбить текст на фрагменты по границам слов.

    Размер и перекрытие задаются в СИМВОЛАХ (как в методичке ЛР9).
    Границы фрагментов выравниваются по пробелу, чтобы не разрывать слова.
    """
    if not text:
        return []
    text = " ".join(text.split())  # нормализация пробелов
    if chunk_size <= 0:
        raise ValueError("chunk_size должен быть положительным")
    if not 0 <= overlap < chunk_size:
        raise ValueError(f"Требуется 0 <= overlap < chunk_size, получено overlap={overlap}")

    fragments = []
    pos = 0
    while pos < len(text):
        end = min(pos + chunk_size, len(text))
        # Если не последний фрагмент — попробовать разрезать по пробелу
        if end < len(text):
            cut = text.rfind(" ", pos + chunk_size // 2, end)
            if cut > pos:
                end = cut
        fragment = text[pos:end].strip()
        if fragment:
            fragments.append(fragment)
        if end >= len(text):
            break
        pos = max(pos + 1, end - overlap)
    return fragments


def chunk_corpus(docs: Iterable[dict],
                 chunk_size: int = 600,
                 overlap: int = 100) -> list[dict]:
    """Разбить корпус документов на фрагменты с метаданными.

    Возвращает список:
        {chunk_id, doc_id, source, page, access_group, text}
    """
    chunks = []
    for doc in docs:
        fragments = split_text(doc["text"], chunk_size, overlap)
        for i, frag in enumerate(fragments):
            chunks.append({
                "chunk_id": f'{doc["doc_id"]}:{i}',
                "doc_id": doc["doc_id"],
                "title": doc.get("title", ""),
                "source": doc.get("source", "unknown"),
                "page": doc.get("page", ""),
                "access_group": doc.get("access_group", "all"),
                "text": frag,
            })
    return chunks


def save_chunks(chunks: list[dict], path: str | Path):
    """Сохранить фрагменты в JSONL."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    # Демо: загрузить корпус и разбить на фрагменты
    docs = load_corpus()
    print(f"Документов: {len(docs)}")
    for size, overlap in [(300, 100), (600, 100), (1200, 100)]:
        chunks = chunk_corpus(docs, size, overlap)
        print(f"  chunk_size={size}, overlap={overlap}: {len(chunks)} фрагментов")
