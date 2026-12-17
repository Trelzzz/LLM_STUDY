"""Поиск top-k: python src/search.py "что делать если украли пароль" --model lsa-word -k 3
Фильтр прав: --access общий ИТ  (запрещённые документы отсекаются до ранжирования)."""
import argparse
from common import ROOT, load_jsonl, make_embedder, Index

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--model", default="lsa-word")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--access", nargs="*", default=None, help="разрешённые уровни доступа")
    args = ap.parse_args()
    d = ROOT / "index" / args.model.replace(":", "_").replace("/", "_")
    if (d / "index.pkl").exists():
        idx = Index.load(d)
    else:
        idx = Index(make_embedder(args.model), load_jsonl(ROOT / "data" / "corpus.jsonl"))
    for i, s in idx.search(args.query, args.k, set(args.access) if args.access else None):
        it = idx.items[i]
        print(f"{it['id']}  score={s:.3f}  [{it['category']}, доступ: {it['access']}]  {it['text']}")

if __name__ == "__main__":
    main()
