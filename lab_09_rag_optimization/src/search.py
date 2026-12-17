"""search.py — реализация трёх способов поиска для ЛР9.

Поддерживаемые режимы:
    dense   — плотный семантический поиск (sentence-transformers + cosine)
    lexical — лексический поиск (TF-IDF char n-grams)
    hybrid  — гибридный через Reciprocal Rank Fusion (RRF)

Использование:
    from search import SearchEngine
    engine = SearchEngine(chunks, mode="hybrid")
    results = engine.retrieve("вопрос", k=4)
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

# Параметр RRF: сглаживающая константа
RRF_C = 60


class SearchEngine:
    """Универсальный движок поиска с тремя режимами.

    Строит индекс один раз, потом переиспользует для любых запросов.
    """

    def __init__(self, chunks: list[dict],
                 mode: str = "dense",
                 embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        if mode not in ("dense", "lexical", "hybrid"):
            raise ValueError(f"Неизвестный режим: {mode}. Допустимы: dense, lexical, hybrid")
        self.mode = mode
        self.chunks = chunks
        self.embedding_model_name = embedding_model
        self._dense_model = None
        self._dense_emb = None
        self._tfidf = None
        self._lex_matrix = None
        self._build()

    def _build(self):
        """Построить нужные индексы в зависимости от режима."""
        texts = [c["text"] for c in self.chunks]

        if self.mode in ("dense", "hybrid"):
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise ImportError(
                    "pip install sentence-transformers"
                ) from e
            self._dense_model = SentenceTransformer(self.embedding_model_name)
            self._dense_emb = np.asarray(
                self._dense_model.encode(texts, normalize_embeddings=True,
                                         show_progress_bar=False),
                dtype=np.float32,
            )

        if self.mode in ("lexical", "hybrid"):
            from sklearn.feature_extraction.text import TfidfVectorizer
            # Char n-grams лучше работают для русского языка
            self._tfidf = TfidfVectorizer(analyzer="char", ngram_range=(3, 5))
            self._lex_matrix = self._tfidf.fit_transform(texts)

    def retrieve(self, query: str, k: int = 4) -> list[dict]:
        """Найти top-k фрагментов. Возвращает:
            [{chunk_id, doc_id, source, page, text, score, rank}]
        """
        if self.mode == "dense":
            order, scores = self._dense_search(query, k)
        elif self.mode == "lexical":
            order, scores = self._lexical_search(query, k)
        else:  # hybrid
            order, scores = self._hybrid_search(query, k)

        results = []
        for rank, idx in enumerate(order[:k], start=1):
            chunk = self.chunks[idx]
            results.append({
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "source": chunk.get("source", "unknown"),
                "page": chunk.get("page", ""),
                "access_group": chunk.get("access_group", "all"),
                "text": chunk["text"],
                "score": float(scores[idx]),
                "rank": rank,
            })
        return results

    def _dense_search(self, query: str, k: int):
        """Плотный поиск: косинусное сходство нормализованных эмбеддингов."""
        q_vec = np.asarray(
            self._dense_model.encode([query], normalize_embeddings=True,
                                     show_progress_bar=False)[0],
            dtype=np.float32,
        )
        scores = self._dense_emb @ q_vec
        order = np.argsort(-scores)
        return order, scores

    def _lexical_search(self, query: str, k: int):
        """Лексический поиск: TF-IDF + косинусное сходство."""
        q_vec = self._tfidf.transform([query])
        # sparse * sparse.T → sparse, берём диагональ
        scores = (self._lex_matrix @ q_vec.T).toarray().ravel()
        order = np.argsort(-scores)
        return order, scores

    def _hybrid_search(self, query: str, k: int):
        """Гибридный поиск через Reciprocal Rank Fusion.

        Score(d) = 1/(c + rank_dense(d)) + 1/(c + rank_lexical(d))

        Это ранговая, а не вероятностная оценка — она показывает
        консенсус двух рейтингов, а не «вероятность релевантности».
        """
        dense_order, _ = self._dense_search(query, k=len(self.chunks))
        lex_order, _ = self._lexical_search(query, k=len(self.chunks))

        # Ранги каждого документа в каждом рейтинге
        ranks_dense = np.empty(len(self.chunks), dtype=int)
        ranks_lex = np.empty(len(self.chunks), dtype=int)
        ranks_dense[dense_order] = np.arange(1, len(self.chunks) + 1)
        ranks_lex[lex_order] = np.arange(1, len(self.chunks) + 1)

        # RRF score
        scores = 1.0 / (RRF_C + ranks_dense) + 1.0 / (RRF_C + ranks_lex)
        order = np.argsort(-scores)
        return order, scores


if __name__ == "__main__":
    # Демо: сравнить три режима на одном вопросе
    from prepare_chunks import make_chunks
    chunks = make_chunks(600, 100)
    print(f"Фрагментов: {len(chunks)}\n")

    q = "Какая минимальная длина пароля?"
    print(f"Вопрос: {q}\n")

    for mode in ["dense", "lexical", "hybrid"]:
        print(f"=== {mode} ===")
        engine = SearchEngine(chunks, mode=mode)
        for r in engine.retrieve(q, k=3):
            print(f"  [{r['rank']}] {r['chunk_id']} score={r['score']:.4f}")
            print(f"      {r['text'][:80]}...")
        print()
