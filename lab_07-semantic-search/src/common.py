"""Общие функции: загрузка данных, эмбеддеры, разбиение на фрагменты, метрики."""
import json, re, time, pickle
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent.parent


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------- эмбеддеры
class TfidfBaseline:
    """Базовая линия: ключевой поиск (TF-IDF по словам, без стемминга)."""
    name = "tfidf"
    kind = "keyword"

    def fit(self, texts):
        self.vec = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b", sublinear_tf=True)
        self.vec.fit(texts)
        return self

    def encode_docs(self, texts):
        return self.vec.transform(texts)           # sparse, L2-нормированные

    def encode_query(self, text):
        return self.vec.transform([text])

    def scores(self, doc_mat, q):
        return (doc_mat @ q.T).toarray().ravel()


class LSAEmbedder:
    """Офлайн-эмбеддер: TF-IDF -> TruncatedSVD (латентно-семантический анализ).
    Не нейросеть: используется как запасной вариант, когда нет доступа к HuggingFace."""
    kind = "dense"

    def __init__(self, analyzer="word"):
        self.analyzer = analyzer
        self.name = f"lsa-{analyzer}"

    def fit(self, texts):
        if self.analyzer == "word":
            self.vec = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b", sublinear_tf=True)
        else:
            self.vec = TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        X = self.vec.fit_transform(texts)
        n = int(min(100, max(2, len(texts) // 2), X.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=n, random_state=0).fit(X)
        return self

    def _enc(self, texts):
        return normalize(self.svd.transform(self.vec.transform(texts)))

    def encode_docs(self, texts):
        return self._enc(texts)

    def encode_query(self, text):
        return self._enc([text])[0]

    def scores(self, doc_mat, q):
        return doc_mat @ q


class STEmbedder:
    """Нейросетевая модель sentence-transformers (требует загрузки модели с HuggingFace)."""
    kind = "dense"

    def __init__(self, model_name):
        from sentence_transformers import SentenceTransformer   # импорт здесь, чтобы не требовать пакет для LSA
        self.model_name = model_name
        self.name = f"st:{model_name}"
        self.model = SentenceTransformer(model_name)
        # модели семейства E5 требуют префиксы (см. карточку модели)
        self.qp, self.dp = ("query: ", "passage: ") if "e5" in model_name.lower() else ("", "")

    def fit(self, texts):
        return self

    def encode_docs(self, texts):
        return self.model.encode([self.dp + t for t in texts], normalize_embeddings=True)

    def encode_query(self, text):
        return self.model.encode([self.qp + text], normalize_embeddings=True)[0]

    def scores(self, doc_mat, q):
        return doc_mat @ q       # косинус, т.к. векторы нормализованы

    def __getstate__(self):
        return {"model_name": self.model_name}

    def __setstate__(self, s):
        self.__init__(s["model_name"])


def make_embedder(spec):
    if spec == "tfidf":
        return TfidfBaseline()
    if spec == "lsa-word":
        return LSAEmbedder("word")
    if spec == "lsa-char":
        return LSAEmbedder("char")
    if spec.startswith("st:"):
        return STEmbedder(spec[3:])
    raise ValueError(f"неизвестный метод: {spec}")


# ---------------------------------------------------------------- индекс
class Index:
    def __init__(self, embedder, items):
        """items: список словарей с ключами id, text и метаданными (category, access, ...)."""
        self.emb = embedder
        self.items = items
        t0 = time.perf_counter()
        embedder.fit([x["text"] for x in items])
        self.mat = embedder.encode_docs([x["text"] for x in items])
        self.build_time = time.perf_counter() - t0

    def dim(self):
        return int(self.mat.shape[1])

    def search(self, query, k=5, allowed_access=None):
        """top-k. allowed_access — множество допустимых уровней доступа;
        фильтрация применяется ДО ранжирования (запрещённые записи не попадают в выдачу)."""
        q = self.emb.encode_query(query)
        s = np.asarray(self.emb.scores(self.mat, q), dtype=float)
        if allowed_access is not None:
            mask = np.array([x.get("access", "общий") in allowed_access for x in self.items])
            s = np.where(mask, s, -np.inf)
        order = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in order if np.isfinite(s[i])]

    def save(self, directory):
        directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
        with open(directory / "index.pkl", "wb") as f:
            pickle.dump(self, f)
        with open(directory / "meta.json", "w", encoding="utf-8") as f:
            json.dump({"method": self.emb.name, "dim": self.dim(), "n": len(self.items),
                       "build_time_s": round(self.build_time, 4)}, f, ensure_ascii=False, indent=1)

    @staticmethod
    def load(directory):
        # pickle небезопасен для чужих файлов: загружайте только собственные индексы
        with open(Path(directory) / "index.pkl", "rb") as f:
            return pickle.load(f)


# ---------------------------------------------------------------- разбиение
def sentence_spans(text):
    spans, pos = [], 0
    for m in re.finditer(r"(?<=[.!?])\s+|\n+", text):
        if m.start() > pos:
            spans.append((pos, m.start()))
        pos = m.end()
    if pos < len(text):
        spans.append((pos, len(text)))
    return spans


def chunk_text(text, size, overlap):
    """Жадное разбиение по границам предложений: фрагмент <= size символов
    (если одно предложение длиннее — оно идёт отдельным фрагментом), перекрытие <= overlap символов."""
    sp = sentence_spans(text)
    chunks, i = [], 0
    while i < len(sp):
        j = i + 1
        while j < len(sp) and sp[j][1] - sp[i][0] <= size:
            j += 1
        chunks.append((sp[i][0], sp[j - 1][1]))
        if j >= len(sp):
            break
        k = j
        while k - 1 > i and sp[j - 1][1] - sp[k - 1][0] <= overlap:
            k -= 1
        i = k
    return chunks


# ---------------------------------------------------------------- метрики
def metrics_for_query(ranked_ids, relevant, ks=(1, 3, 5)):
    rel = set(relevant)
    out = {}
    for k in ks:
        hit = sum(1 for d in ranked_ids[:k] if d in rel)
        out[f"P@{k}"] = hit / k
        out[f"R@{k}"] = hit / len(rel)
    rr = 0.0
    first = None
    for r, d in enumerate(ranked_ids, 1):
        if d in rel:
            rr, first = 1.0 / r, r
            break
    out["RR"] = rr
    out["first_rank"] = first
    return out


def measure_latency(fn, repeats=30):
    fn()  # прогрев
    t = []
    for _ in range(repeats):
        t0 = time.perf_counter(); fn(); t.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(t))
