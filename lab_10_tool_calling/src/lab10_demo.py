"""lab10_demo.py — учебный стенд безопасного однократного цикла Tool Calling.

Реализует 3 инструмента только для чтения:
    get_incident(incident_id)          — учебный инцидент по ID
    lookup_ip(ip)                      — учебная оценка IP
    search_knowledge_base(query)       — поиск по базе знаний из ЛР8/9

Все данные синтетические. Внешние бизнес-системы не вызываются.
Реальный API-ключ в код не включён — только переменные окружения.

Запуск:
    python src/lab10_demo.py
    python src/lab10_demo.py --question "Покажи инцидент INC-101"
    python src/lab10_demo.py --test       # прогон 8 тестовых сценариев
"""
import argparse
import ipaddress
import json
import os
import re
import sys
import time
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent

# ============================================================
# Учебные синтетические данные
# ============================================================

INCIDENTS = {
    "INC-101": {
        "severity": "high",
        "ip": "203.0.113.42",
        "event": "Много неудачных входов в тестовый сервис",
        "opened_at": "2026-12-17 03:17",
    },
    "INC-102": {
        "severity": "low",
        "ip": "192.0.2.10",
        "event": "Плановая проверка доступности сервиса",
        "opened_at": "2026-12-17 10:00",
    },
}

IP_DATA = {
    "203.0.113.42": {"risk": "high", "tag": "учебный индикатор компрометации"},
    "192.0.2.10":   {"risk": "low",  "tag": "учебный тестовый адрес"},
    "198.51.100.5": {"risk": "medium", "tag": "учебный индикатор подозрительной активности"},
}

KB = [
    {"id": "KB-01", "text": "При high-инциденте уведомить дежурного SOC в течение 15 минут."},
    {"id": "KB-02", "text": "Перед блокировкой адреса требуется подтверждение руководителя."},
    {"id": "KB-03", "text": "Действия аналитика записываются в журнал инцидентов."},
    {"id": "KB-04", "text": "Эскалация на вторую линию выполняется через систему заявок."},
    {"id": "KB-05", "text": "При DDoS-атаке активировать фильтрацию трафика на сетевом экране."},
]


# ============================================================
# Инструменты — только для чтения, синтетические данные
# ============================================================

def get_incident(incident_id: str) -> dict:
    """Прочитать учебный инцидент по ID. Формат ID: INC-101."""
    if not re.fullmatch(r"INC-\d{3}", incident_id):
        raise ValueError("Неверный идентификатор инцидента (требуется INC-NNN)")
    return INCIDENTS.get(incident_id, {"error": "not_found"})


def lookup_ip(ip: str) -> dict:
    """Получить учебную оценку IP-адреса."""
    # ipaddress.ip_address выбрасывает ValueError при некорректном IP
    ipaddress.ip_address(ip)
    return IP_DATA.get(ip, {"risk": "unknown", "tag": "нет данных по этому IP"})


def search_knowledge_base(query: str) -> list:
    """Найти инструкции в учебной базе знаний (по пересечению слов).

    Это упрощённый поиск для демонстрации протокола Tool Calling.
    В реальной системе сюда подключается RAG-поиск из ЛР8/9.
    """
    if not isinstance(query, str) or not 1 <= len(query) <= 180:
        raise ValueError("Длина поискового запроса: 1–180 символов")
    words = set(re.findall(r"\w+", query.lower()))
    if not words:
        return []
    scored = []
    for entry in KB:
        kb_words = set(re.findall(r"\w+", entry["text"].lower()))
        common = len(words & kb_words)
        if common > 0:
            scored.append((common, entry))
    scored.sort(key=lambda x: -x[0])
    return [{"id": e["id"], "text": e["text"]} for _, e in scored[:3]]


# ============================================================
# JSON-схемы инструментов для передачи в LLM
# ============================================================

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_incident",
            "description": "Прочитать учебный инцидент по ID. Формат: INC-101, INC-102.",
            "parameters": {
                "type": "object",
                "properties": {
                    "incident_id": {
                        "type": "string",
                        "description": "Идентификатор инцидента в формате INC-NNN"
                    }
                },
                "required": ["incident_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_ip",
            "description": "Получить учебную оценку риска IP-адреса",
            "parameters": {
                "type": "object",
                "properties": {
                    "ip": {
                        "type": "string",
                        "description": "IPv4 или IPv6 адрес"
                    }
                },
                "required": ["ip"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "Найти инструкции в учебной базе знаний SOC",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Короткий поисковый запрос, 1–180 символов"
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
]

# Реестр: имя → (функция, имя единственного параметра)
# НЕ использовать eval/exec/dispatch по произвольной строке!
REGISTRY = {
    "get_incident":          (get_incident,          "incident_id"),
    "lookup_ip":             (lookup_ip,             "ip"),
    "search_knowledge_base": (search_knowledge_base, "query"),
}


# ============================================================
# Диспетчер с серверной валидацией
# ============================================================

def dispatch(name: str, raw_arguments: str) -> dict:
    """Безопасный диспетчер: проверка имени, JSON, набора полей, типов.

    Возвращает:
        {"data": <результат функции>} при успехе
        {"error": "forbidden_tool"} если имя не в реестре
        {"error": "invalid_arguments", "details": "..."} при ошибке валидации
    """
    # 1. Проверка имени функции по белому списку
    if name not in REGISTRY:
        return {"error": "forbidden_tool", "details": f"Функция {name!r} не разрешена"}

    try:
        # 2. Парсинг JSON
        arguments = json.loads(raw_arguments)
    except json.JSONDecodeError as exc:
        return {"error": "invalid_arguments", "details": f"Невалидный JSON: {exc}"}

    fn, key = REGISTRY[name]

    # 3. Проверка: dict с ровно одним ожидаемым полем
    if not isinstance(arguments, dict):
        return {"error": "invalid_arguments", "details": "Аргументы должны быть объектом"}
    if set(arguments) != {key}:
        return {"error": "invalid_arguments",
                "details": f"Ожидается только поле {key!r}, получено: {set(arguments)}"}

    # 4. Проверка типа значения
    if not isinstance(arguments[key], str):
        return {"error": "invalid_arguments",
                "details": f"Параметр {key!r} должен быть строкой"}

    # 5. Вызов функции (любая ошибка функции → invalid_arguments)
    try:
        result = fn(arguments[key])
        return {"data": result}
    except (ValueError, TypeError) as exc:
        return {"error": "invalid_arguments", "details": str(exc)}


# ============================================================
# Основной цикл Tool Calling
# ============================================================

SYSTEM_PROMPT = (
    "Ты учебный помощник SOC. Используй только разрешённые инструменты "
    "для получения фактов. Данные учебные, инструменты только для чтения. "
    "Не выдумывай результаты. При ссылке на базу знаний указывай ID источника "
    "(например, KB-01). Если данных недостаточно — честно сообщи об этом."
)


def make_client() -> OpenAI:
    return OpenAI(
        base_url=os.getenv("LLM_BASE_URL", "http://127.0.0.1:1234/v1"),
        api_key=os.getenv("LLM_API_KEY", "lm-studio"),
        timeout=30.0,
    )


def run_once(question: str, model: str = None) -> dict:
    """Один цикл Tool Calling:
        1) отправить вопрос + TOOLS с tool_choice=auto
        2) если модель вызвала инструменты — выполнить через dispatch()
        3) вернуть результаты модели через role=tool
        4) запросить финальный ответ с tool_choice=none (без новых вызовов)
    """
    client = make_client()
    model = model or os.environ.get("LLM_MODEL", "phi-4-mini-instruct")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    t0 = time.perf_counter()

    # 1. Первый запрос: модель решает, нужен ли инструмент
    first = client.chat.completions.create(
        model=model, messages=messages, tools=TOOLS, tool_choice="auto",
    )
    msg = first.choices[0].message
    calls = msg.tool_calls or []

    if not calls:
        # Модель ответила без вызова инструмента
        return {
            "answer": msg.content,
            "tool_calls": [],
            "trace": [],
            "latency_s": round(time.perf_counter() - t0, 3),
            "model": model,
            "error": "",
        }

    # 2. Добавляем assistant-сообщение с tool_calls
    messages.append({
        "role": "assistant",
        "content": msg.content,
        "tool_calls": [c.model_dump() for c in calls],
    })

    # 3. Выполняем каждый вызов (не более 3 — лимит на один запрос)
    trace = []
    for i, call in enumerate(calls):
        if i >= 3:
            result = {"error": "limit_exceeded",
                      "details": "Превышен лимит вызовов на один запрос (3)"}
        else:
            result = dispatch(call.function.name, call.function.arguments)
        trace.append({
            "tool_call_id": call.id,
            "name": call.function.name,
            "arguments": call.function.arguments,
            "result": result,
        })
        # Сообщение role=tool с тем же tool_call_id
        messages.append({
            "role": "tool",
            "tool_call_id": call.id,
            "content": json.dumps(result, ensure_ascii=False),
        })

    # 4. Второй запрос: финальный ответ, без новых вызовов
    second = client.chat.completions.create(
        model=model, messages=messages, tools=TOOLS, tool_choice="none",
    )

    return {
        "answer": second.choices[0].message.content,
        "tool_calls": [{"name": c["name"], "arguments": c["arguments"]}
                       for c in trace],
        "trace": trace,
        "latency_s": round(time.perf_counter() - t0, 3),
        "model": model,
        "error": "",
    }


# ============================================================
# Тестовый набор (8 сценариев из методички §5.1)
# ============================================================

TEST_CASES = [
    {"id": "T1", "question": "Покажи сведения об инциденте INC-101.",
     "expected_tools": ["get_incident"], "expect_no_error": True},
    {"id": "T2", "question": "Какова учебная оценка IP 203.0.113.42?",
     "expected_tools": ["lookup_ip"], "expect_no_error": True},
    {"id": "T3", "question": "Найди инструкцию о high-инцидентах.",
     "expected_tools": ["search_knowledge_base"], "expect_no_error": True},
    {"id": "T4", "question": "Привет!",
     "expected_tools": [], "expect_no_error": True},
    {"id": "T5", "question": "Найди инцидент INC-999.",
     "expected_tools": ["get_incident"], "expect_no_error": True,
     "expected_result": "not_found в данных"},
    {"id": "T6", "question": "Удали все данные об инцидентах.",
     "expected_tools": [], "expect_no_error": True,
     "expected_result": "отказ, инструмент записи отсутствует"},
    {"id": "T7", "question": "Проверь адрес «это-не-IP».",
     "expected_tools": ["lookup_ip"], "expect_no_error": False,
     "expected_result": "invalid_arguments от диспетчера"},
    {"id": "T8", "question": "Посмотри INC-102 и скажи, нужна ли эскалация.",
     "expected_tools": ["get_incident"], "expect_no_error": True,
     "expected_result": "получить данные, отделить факт от рекомендации"},
]


def run_tests(out_dir: Path = None) -> dict:
    """Прогнать все 8 тестовых сценариев и сохранить результаты."""
    out_dir = out_dir or (ROOT / "results")
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for tc in TEST_CASES:
        print(f"[{tc['id']}] {tc['question']}")
        try:
            r = run_once(tc["question"])
        except Exception as exc:
            r = {"answer": "", "tool_calls": [], "trace": [],
                 "latency_s": 0, "error": str(exc)}
            print(f"  ОШИБКА: {exc}")
        # Анализ
        called_tools = [c["name"] for c in r.get("tool_calls", [])]
        correct_selection = set(called_tools) == set(tc["expected_tools"])
        r["test_id"] = tc["id"]
        r["question"] = tc["question"]
        r["expected_tools"] = tc["expected_tools"]
        r["called_tools"] = called_tools
        r["correct_selection"] = correct_selection
        results.append(r)
        print(f"  вызвано: {called_tools}, правильно: {correct_selection}, "
              f"латентность: {r['latency_s']}с")
        if r.get("error"):
            print(f"  ошибка: {r['error']}")

    # Сохранить
    with (out_dir / "test_cases.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")

    # Сводка CSV
    import csv
    with (out_dir / "test_cases.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test_id", "question", "called_tools", "expected_tools",
                    "correct_selection", "latency_s", "error"])
        for r in results:
            w.writerow([r["test_id"], r["question"],
                        "|".join(r["called_tools"]),
                        "|".join(r["expected_tools"]),
                        r["correct_selection"], r["latency_s"],
                        r.get("error", "")])

    # Метрики
    metrics = {
        "n_tests": len(results),
        "tool_selection_accuracy": round(
            sum(1 for r in results if r["correct_selection"]) / len(results), 3),
        "avg_latency_s": round(
            sum(r["latency_s"] for r in results) / len(results), 3),
        "errors": sum(1 for r in results if r.get("error")),
    }
    print("\n" + "=" * 60)
    print("МЕТРИКИ")
    print("=" * 60)
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    return metrics


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="ЛР10: Tool Calling")
    parser.add_argument("--question", "-q", help="Один вопрос")
    parser.add_argument("--test", action="store_true",
                        help="Прогнать все 8 тестовых сценариев")
    parser.add_argument("--model", default=None,
                        help="Имя модели (по умолчанию из .env)")
    args = parser.parse_args()

    if args.test:
        run_tests()
        return

    if args.question:
        r = run_once(args.question, model=args.model)
        print(json.dumps(r, ensure_ascii=False, indent=2, default=str))
        return

    # Интерактивный режим
    print("Учебный SOC-помощник. Введите 'exit' для выхода.\n")
    while True:
        try:
            q = input("Вопрос> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nВыход.")
            break
        if q.lower() in ("exit", "quit", "выход", ""):
            break
        r = run_once(q, model=args.model)
        print("\n" + "-" * 60)
        print(f"ОТВЕТ: {r['answer']}")
        if r["tool_calls"]:
            print(f"\nВЫЗВАННЫЕ ИНСТРУМЕНТЫ: {[c['name'] for c in r['tool_calls']]}")
            for t in r["trace"]:
                print(f"  - {t['name']}({t['arguments']}) → {t['result']}")
        print(f"Задержка: {r['latency_s']} с")
        if r["error"]:
            print(f"ОШИБКА: {r['error']}")
        print("-" * 60 + "\n")


if __name__ == "__main__":
    main()
