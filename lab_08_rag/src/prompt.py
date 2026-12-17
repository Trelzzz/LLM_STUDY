"""prompt.py — формирование контекста и системная инструкция для RAG.

По методичке ЛР8 §2.5: каждый фрагмент получает метку [S1], [S2], ...
Системная инструкция ограничивает модель предоставленным контекстом.
"""

SYSTEM_PROMPT = """Ты отвечаешь по базе знаний.
Используй только факты из блока CONTEXT.
После каждого существенного утверждения указывай источник вида [S1].
Если данных для уверенного ответа нет, напиши: «В предоставленных источниках недостаточно информации».
Не придумывай документы, страницы, ссылки и факты.
"""


def build_context(results: list[dict]) -> str:
    """Собрать найденные фрагменты в текстовый блок с метками источников.

    Формат:
        [S1] source=policy.pdf id=P-004:0 page=9
        <текст фрагмента>

        [S2] source=...
        <текст>
    """
    blocks = []
    for i, item in enumerate(results, start=1):
        source = item.get("source", "unknown")
        chunk_id = item.get("chunk_id", "?")
        page = item.get("page", "")
        page_part = f" page={page}" if page else ""
        blocks.append(
            f"[S{i}] source={source} id={chunk_id}{page_part}\n{item['text']}"
        )
    return "\n\n".join(blocks)


def build_user_message(question: str, context: str) -> str:
    """Упаковать вопрос и контекст в пользовательское сообщение для LLM."""
    return f"CONTEXT:\n{context}\n\nQUESTION:\n{question}"


def build_messages(question: str, context: str) -> list[dict]:
    """Собрать полный список сообщений для chat completions API."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_message(question, context)},
    ]


if __name__ == "__main__":
    # Демо
    demo_results = [
        {"chunk_id": "P-004:0", "source": "security_policy.pdf",
         "page": "9", "text": "Минимальная длина пароля — 12 символов..."},
        {"chunk_id": "P-004:1", "source": "security_policy.pdf",
         "page": "9", "text": "Срок действия пароля — 90 дней..."},
    ]
    print(build_context(demo_results))
    print("\n---\n")
    print(build_messages("Какая длина пароля?", build_context(demo_results)))
