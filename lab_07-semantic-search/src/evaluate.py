"""Полная оценка: основной эксперимент, схемы разбиения A/B, сравнение моделей.
python src/evaluate.py --methods tfidf lsa-word lsa-char st:intfloat/multilingual-e5-small st:sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
Модели, которые не удалось загрузить, пропускаются; причина записывается в metrics.json."""
import argparse, csv, json, platform, os, sys, time, datetime
import numpy as np
import sklearn
from common import (ROOT, load_jsonl, make_embedder, Index, chunk_text,
                    metrics_for_query, measure_latency)

SCHEMES = {"A": {"size": 400, "overlap": 80}, "B": {"size": 1000, "overlap": 200}}
KS = (1, 3, 5)


def agg(rows):
    keys = [f"P@{k}" for k in KS] + [f"R@{k}" for k in KS] + ["RR"]
    out = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    out["MRR"] = out.pop("RR")
    out["latency_ms"] = float(np.mean([r["latency_ms"] for r in rows]))
    out["n_queries"] = len(rows)
    return out


def run_main(spec, emb, corpus, queries, res_rows, pq_rows, topn=10):
    idx = Index(emb, corpus)
    rows = []
    for q in queries:
        hits = idx.search(q["query"], topn)
        ranked = [corpus[i]["id"] for i, _ in hits]
        m = metrics_for_query(ranked, q["relevant"], KS)
        m["latency_ms"] = measure_latency(lambda: idx.search(q["query"], 5))
        rows.append(m)
        for r, (i, s) in enumerate(hits, 1):
            res_rows.append(["main", spec, q["id"], q["query"], r, corpus[i]["id"], "", f"{s:.4f}", int(corpus[i]["id"] in q["relevant"])])
        pq_rows.append(["main", spec, q["id"], q["query"], ranked[0] if ranked else "", " ".join(ranked[:3]),
                        m["first_rank"] or "", f"{m['latency_ms']:.3f}"])
    res = agg(rows)
    res.update({"dim": idx.dim(), "build_time_s": idx.build_time, "n_items": len(corpus)})
    return res


def run_chunks(spec, scheme, long_docs, long_q, res_rows, pq_rows, topn=10):
    p = SCHEMES[scheme]
    items = []
    for d in long_docs:
        for n, (a, b) in enumerate(chunk_text(d["text"], p["size"], p["overlap"])):
            items.append({"id": f"{d['id']}#{n}", "doc": d["id"], "start": a, "end": b,
                          "text": d["text"][a:b], "access": "общий", "category": d["title"]})
    emb = make_embedder(spec)
    idx = Index(emb, items)
    docs = {d["id"]: d["text"] for d in long_docs}
    rows = []
    for q in long_q:
        s0 = docs[q["doc"]].find(q["answer"]); s1 = s0 + len(q["answer"])
        rel = {it["id"] for it in items if it["doc"] == q["doc"] and it["start"] <= s0 and s1 <= it["end"]}
        hits = idx.search(q["query"], topn)
        ranked = [items[i]["id"] for i, _ in hits]
        m = metrics_for_query(ranked, rel, KS)
        # в схеме с перекрытием ответ может лежать в 2 фрагментах: R@k = «нашли ли хоть один»
        for k in KS:
            m[f"R@{k}"] = 1.0 if any(d in rel for d in ranked[:k]) else 0.0
        m["latency_ms"] = measure_latency(lambda: idx.search(q["query"], 5))
        rows.append(m)
        for r, (i, s) in enumerate(hits, 1):
            res_rows.append([f"chunks-{scheme}", spec, q["id"], q["query"], r, items[i]["doc"], items[i]["id"], f"{s:.4f}", int(items[i]["id"] in rel)])
        pq_rows.append([f"chunks-{scheme}", spec, q["id"], q["query"], ranked[0], " ".join(ranked[:3]),
                        m["first_rank"] or "", f"{m['latency_ms']:.3f}"])
    res = agg(rows)
    lens = [len(it["text"]) for it in items]
    res.update({"dim": idx.dim(), "build_time_s": idx.build_time, "n_items": len(items),
                "size": p["size"], "overlap": p["overlap"], "mean_chunk_chars": float(np.mean(lens))})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["tfidf", "lsa-word", "lsa-char"])
    args = ap.parse_args()
    D = ROOT / "data"
    corpus, queries = load_jsonl(D / "corpus.jsonl"), load_jsonl(D / "queries.jsonl")
    long_docs, long_q = load_jsonl(D / "long_docs.jsonl"), load_jsonl(D / "long_queries.jsonl")

    out = {"main": {}, "chunking": {"A": {}, "B": {}}, "skipped": {}, "methods": [],
           "chunk_schemes": SCHEMES,
           "environment": {"date": datetime.datetime.now().isoformat(timespec="seconds"),
                           "python": sys.version.split()[0], "platform": platform.platform(),
                           "processor": platform.processor() or platform.machine(),
                           "cpu_count": os.cpu_count(), "device": "CPU",
                           "numpy": np.__version__, "scikit-learn": sklearn.__version__,
                           "n_corpus": len(corpus), "n_queries": len(queries),
                           "n_long_docs": len(long_docs), "n_long_queries": len(long_q)}}
    try:
        import sentence_transformers
        out["environment"]["sentence-transformers"] = sentence_transformers.__version__
    except Exception:
        pass
    res_rows, pq_rows = [], []
    for spec in args.methods:
        try:
            make_embedder(spec)  # проверка доступности модели
        except Exception as e:
            out["skipped"][spec] = f"{type(e).__name__}: {str(e)[:160]}"
            print(f"[пропуск] {spec}: {out['skipped'][spec]}")
            continue
        print(f"== {spec}")
        out["methods"].append(spec)
        out["main"][spec] = run_main(spec, make_embedder(spec), corpus, queries, res_rows, pq_rows)
        for sc in SCHEMES:
            out["chunking"][sc][spec] = run_chunks(spec, sc, long_docs, long_q, res_rows, pq_rows)

    R = ROOT / "results"; R.mkdir(exist_ok=True)
    with open(R / "search_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["experiment", "method", "query_id", "query", "rank", "doc_id", "chunk_id", "score", "relevant"]); w.writerows(res_rows)
    with open(R / "per_query.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["experiment", "method", "query_id", "query", "top1", "top3", "first_relevant_rank", "latency_ms"]); w.writerows(pq_rows)
    with open(R / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("\nMain experiment (k=3):")
    for m, r in out["main"].items():
        print(f"{m:34s} P@3={r['P@3']:.3f} R@3={r['R@3']:.3f} MRR={r['MRR']:.3f} lat={r['latency_ms']:.2f} ms")

if __name__ == "__main__":
    main()
