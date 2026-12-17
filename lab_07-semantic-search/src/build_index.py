"""Построение индекса: python src/build_index.py --model lsa-word
Примеры моделей: tfidf | lsa-word | lsa-char | st:intfloat/multilingual-e5-small"""
import argparse
from common import ROOT, load_jsonl, make_embedder, Index

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lsa-word")
    ap.add_argument("--corpus", default=str(ROOT / "data" / "corpus.jsonl"))
    args = ap.parse_args()
    items = load_jsonl(args.corpus)
    idx = Index(make_embedder(args.model), items)
    out = ROOT / "index" / args.model.replace(":", "_").replace("/", "_")
    idx.save(out)
    print(f"{args.model}: {len(items)} документов, размерность {idx.dim()}, "
          f"время построения {idx.build_time:.3f} с -> {out}")

if __name__ == "__main__":
    main()
