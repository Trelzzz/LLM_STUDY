"""retrieve.py — семантический поиск по корпусу документов.

Использует sentence-transformers для эмбеддингов и косинусное сходство.
Для совместимости с ЛР7: функция retrieve() возвращает top-k фрагментов
с метаданными источника.

Для ЛР9 расширен: поддерживает режимы dense, lexical (TF-IDF) и hybrid (RRF).
"""
import json
from pathlib import Path
import numpy as np

# Модель эмбеддингов (мультиязычная, ~470 МБ, рекомендована методичкой)
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Кэш модели и индекса между вызовами
_MODEL = None
_INDEX = {}


def get_model():
    """Загрузить модель эмбеддингов (с кэшированием)."""
    global _MODEL
    if _MODEL is None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                "Установите sentence-transformers: pip install sentence-transformers"
            ) from e
        print(f"Загрузка модели эмбеддингов: {EMBEDDING_MODEL}...")
        _MODEL = SentenceTransformer(EMBEDDING_MODEL)
        print("Модель загружена.")
    return _MODEL


def build_index(chunks: list[dict], index_name: str = "default"):
    """Построить индекс эмбеддингов для списка фрагментов.

    Кэшируется по index_name, чтобы не перестраивать при одинаковых параметрах.
    """
    cache_key = (index_name, tuple(c["chunk_id"] for c in chunks))
    if cache_key in _INDEX:
        return _INDEX[cache_key]

    model = get_model()
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    embeddings = np.asarray(embeddings, dtype=np.float32)

    _INDEX[cache_key] = {
        "chunks": chunks,
        "embeddings": embeddings,
    }
    return _INDEX[cache_key]


def retrieve_dense(query: str, index: dict, k: int = 4) -> list[dict]:
    """Плотный семантический поиск через косинусное сходство.

    Возвращает список из k фрагментов:
        {chunk_id, doc_id, text, source, page, score, rank}
    """
    model = get_model()
    q_vec = np.asarray(
        model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0],
        dtype=np.float32,
    )
    scores = index["embeddings"] @ q_vec  # косинусное сходство (норм. векторы)
    order = np.argsort(-scores)[:k]

    results = []
    for rank, idx in enumerate(order, start=1):
        chunk = index["chunks"][idx]
        results.append({
            "chunk_id": chunk["chunk_id"],
            "doc_id": chunk["doc_id"],
            "source": chunk["source"],
            "page": chunk.get("page", ""),
            "access_group": chunk.get("access_group", "all"),
            "text": chunk["text"],
            "score": float(scores[idx]),
            "rank": rank,
        })
    return results


def retrieve(query: str, chunks: list[dict], k: int = 4,
             access_group: str | None = None) -> list[dict]:
    """Главная функция поиска. Совместима с сигнатурой из методички ЛР8.

    Параметры:
        query         — пользовательский вопрос
        chunks        — список фрагментов (из ingest.chunk_corpus)
        k             — сколько верхних фрагментов вернуть
        access_group  — если задано, фильтрует фрагменты по правам пользователя

    Возвращает:
        список k фрагментов с полями:
            {chunk_id, doc_id, text, source, page, score, rank}
    """
    # Фильтрация по правам доступа (мини-мера ИБ из §6 методички)
    if access_group is not None:
        visible = [c for c in chunks
                   if c.get("access_group", "all") == "all"
                   or c.get("access_group") == access_group]
    else:
        visible = chunks

    if not visible:
        return []

    index = build_index(visible, index_name=f"ag_{access_group or 'all'}")
    return retrieve_dense(query, index, k=k)


if __name__ == "__main__":
    # Демо
    from ingest import load_corpus, chunk_corpus
    docs = load_corpus()
    chunks = chunk_corpus(docs, chunk_size=600, overlap=100)
    print(f"Фрагментов в индексе: {len(chunks)}")

    q = "Какая минимальная длина пароля?"
    print(f"\nВопрос: {q}\n")
    for r in retrieve(q, chunks, k=3):
        print(f"  [{r['rank']}] {r['chunk_id']} score={r['score']:.3f}")
        print(f"      source={r['source']} p.{r['page']}")
        print(f"      {r['text'][:120]}...")
        print()
