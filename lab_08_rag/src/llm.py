"""llm.py — обёртка над LM Studio (OpenAI-совместимый API).

Совместима с сигнатурой из методички ЛР8:
    def generate_answer(question, context): return llm_chat(messages)

Все ключи читаются из переменных окружения. В коде ключей нет.
"""
import os
import time
from typing import Iterable

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from openai import OpenAI


def _get_client() -> OpenAI:
    """Создать клиента OpenAI для LM Studio."""
    return OpenAI(
        base_url=os.getenv("LLM_BASE_URL", "http://127.0.0.1:1234/v1"),
        api_key=os.getenv("LLM_API_KEY", "lm-studio"),
        timeout=120.0,
    )


def _get_model() -> str:
    """Имя модели из .env."""
    return os.getenv("LLM_MODEL", "phi-4-mini-instruct")


def llm_chat(messages: list[dict],
             temperature: float = 0.2,
             max_tokens: int = 500) -> dict:
    """Вызвать LLM с сообщениями и вернуть:
        {text, latency_s, prompt_tokens, completion_tokens, finish_reason, error}
    """
    client = _get_client()
    model = _get_model()
    t0 = time.perf_counter()
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        text = resp.choices[0].message.content or ""
        usage = getattr(resp, "usage", None)
        return {
            "text": text,
            "latency_s": round(time.perf_counter() - t0, 3),
            "prompt_tokens": getattr(usage, "prompt_tokens", None) if usage else None,
            "completion_tokens": getattr(usage, "completion_tokens", None) if usage else None,
            "finish_reason": resp.choices[0].finish_reason,
            "error": "",
        }
    except Exception as exc:
        return {
            "text": "",
            "latency_s": round(time.perf_counter() - t0, 3),
            "prompt_tokens": None,
            "completion_tokens": None,
            "finish_reason": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def generate_answer(question: str, context: str) -> str:
    """Совместимость с методичкой: возвращает только текст ответа."""
    from prompt import build_messages
    messages = build_messages(question, context)
    result = llm_chat(messages)
    if result["error"]:
        return f"ОШИБКА: {result['error']}"
    return result["text"]


if __name__ == "__main__":
    # Sanity check: проверить, что LM Studio доступен
    print(f"Base URL: {os.getenv('LLM_BASE_URL', 'http://127.0.0.1:1234/v1')}")
    print(f"Model:    {_get_model()}")
    print("\nОтправляю тестовый запрос...")
    r = llm_chat([{"role": "user", "content": "Ответь одним словом: работает?"}])
    print(f"  Ответ:   {r['text']!r}")
    print(f"  Задержка: {r['latency_s']} с")
    print(f"  Ошибка:  {r['error'] or 'нет'}")
