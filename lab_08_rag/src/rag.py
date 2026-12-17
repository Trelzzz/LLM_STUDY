"""rag.py — основной RAG-конвейер.

Собирает этапы поиска, формирования контекста и генерации ответа.

Запуск:
    python src/rag.py                  # интерактивный режим
    python src/rag.py --question "..." # один вопрос
"""
import argparse
import json
import sys
from pathlib import Path

# Чтобы можно было запускать из src/ и из корня
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ingest import load_corpus, chunk_corpus
from retrieve import retrieve
from prompt import build_context, build_messages
from llm import llm_chat


def rag_answer(question: str, chunks: list[dict], k: int = 4,
               access_group: str | None = None,
               temperature: float = 0.2,
               max_tokens: int = 500) -> dict:
    """Полный RAG-конвейер для одного вопроса.

    Возвращает:
        {question, retrieved, context, answer, latency_s, error}
    """
    # Этап 1: поиск релевантных фрагментов
    retrieved = retrieve(question, chunks, k=k, access_group=access_group)

    # Этап 2: формирование контекста
    context = build_context(retrieved)

    # Этап 3: генерация ответа
    messages = build_messages(question, context)
    llm_result = llm_chat(messages, temperature=temperature, max_tokens=max_tokens)

    return {
        "question": question,
        "retrieved": retrieved,
        "context": context,
        "answer": llm_result["text"],
        "latency_s": llm_result["latency_s"],
        "prompt_tokens": llm_result["prompt_tokens"],
        "completion_tokens": llm_result["completion_tokens"],
        "error": llm_result["error"],
    }


def main():
    parser = argparse.ArgumentParser(description="RAG-конвейер (ЛР8)")
    parser.add_argument("--question", "-q", help="Один вопрос (без интерактивного режима)")
    parser.add_argument("--k", type=int, default=4, help="top-k фрагментов (по умолчанию 4)")
    parser.add_argument("--access-group", default=None,
                        help="Группа прав пользователя (all, soc, admins, hr)")
    parser.add_argument("--corpus", default=str(ROOT / "data" / "corpus.jsonl"))
    parser.add_argument("--chunk-size", type=int, default=600)
    parser.add_argument("--overlap", type=int, default=100)
    args = parser.parse_args()

    print("Загрузка корпуса...")
    docs = load_corpus(args.corpus)
    chunks = chunk_corpus(docs, chunk_size=args.chunk_size, overlap=args.overlap)
    print(f"Документов: {len(docs)}, фрагментов: {len(chunks)}")

    if args.question:
        result = rag_answer(args.question, chunks, k=args.k,
                            access_group=args.access_group)
        print("\n" + "=" * 70)
        print(f"ВОПРОС: {result['question']}")
        print("=" * 70)
        print("\nНАЙДЕННЫЕ ФРАГМЕНТЫ:")
        for r in result["retrieved"]:
            print(f"  [{r['rank']}] {r['chunk_id']} score={r['score']:.3f} "
                  f"({r['source']}, стр. {r['page']})")
        print("\nОТВЕТ МОДЕЛИ:")
        print(result["answer"])
        if result["error"]:
            print(f"\nОШИБКА: {result['error']}")
        print(f"\nЗадержка: {result['latency_s']} с")
        return

    # Интерактивный режим
    print("\nИнтерактивный режим. Введите 'exit' для выхода.\n")
    while True:
        try:
            question = input("Вопрос> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nВыход.")
            break
        if question.lower() in ("exit", "quit", "выход", ""):
            break
        result = rag_answer(question, chunks, k=args.k,
                            access_group=args.access_group)
        print("\n" + "-" * 70)
        print(f"ОТВЕТ: {result['answer']}")
        if result["error"]:
            print(f"ОШИБКА: {result['error']}")
        print(f"Задержка: {result['latency_s']} с")
        print("-" * 70 + "\n")


if __name__ == "__main__":
    main()
