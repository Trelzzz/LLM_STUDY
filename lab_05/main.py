import csv
import json
import os
import time
import requests

# Конфигурация локального API LM Studio
BASE_URL = "http://localhost:1234/v1/chat/completions"

# Укажи идентификатор текущей загруженной модели в LM Studio
# (можно посмотреть в списке моделей или на вкладке Local Server)
MODEL_NAME = "llama-3.2-3b-instruct"

os.makedirs("results", exist_ok=True)


def query_llm(prompt: str, system_prompt: str = "Ты — полезный ИИ-ассистент.", temperature: float = 0.2, max_tokens: int = 512) -> dict:
    """Отправляет запрос в локальный OpenAI-совместимый API и возвращает ответ + метрики."""
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }

    t0 = time.perf_counter()
    response = requests.post(BASE_URL, json=payload, timeout=180)
    response.raise_for_status()
    dt = time.perf_counter() - t0

    data = response.json()
    text = data["choices"][0]["message"]["content"].strip()
    usage = data.get("usage", {})
    completion_tokens = usage.get("completion_tokens", 0)
    prompt_tokens = usage.get("prompt_tokens", 0)

    # Расчёт скорости генерации (токен/с)
    tps = (completion_tokens / dt) if (dt > 0 and completion_tokens > 0) else 0.0

    return {
        "text": text,
        "elapsed_sec": round(dt, 3),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "tokens_per_sec": round(tps, 2),
    }


def run_test_suite(md_lines: list):
    """Задание 2 и 3: 5 базовых запросов из методички."""
    print("\n=== [1/4] Выполнение 5 базовых тестовых запросов ===")
    md_lines.append(f"# Результаты тестирования модели `{MODEL_NAME}`\n")
    md_lines.append("## 1. Пять базовых тестовых запросов (Задание 2 и 3)\n")

    sample_text = (
        "Журнал безопасности зафиксировал серию из 42 неудачных попыток аутентификации "
        "по протоколу RDP с внешнего IP-адреса 185.220.101.4 в течение 3 минут на учётную запись "
        "администратора. После этого был выполнен успешный вход, а затем запущен процесс PowerShell "
        "с закодированной в Base64 командой. Служба SOC заблокировала учётную запись и изолировала хост."
    )

    tests = [
        ("1. Фактологический запрос", "Объясни ровно в 5 предложениях разницу между хэшированием и шифрованием."),
        ("2. Суммаризация", f"Суммаризируй следующий текст в 3 маркированных пунктах:\n\n{sample_text}"),
        ("3. Классификация события ИБ", "Определи категорию события: «пять неуспешных входов, затем успешный вход с нового IP». Ответ дай в формате: «Категория: норма / подозрительно / инцидент» и краткое объяснение в 2 предложениях."),
        ("4. Генерация структурированного ответа (JSON)", "Верни валидный JSON (без markdown-обёртки) с полями risk_level, reason, recommended_action для события: «пять неуспешных входов, затем успешный вход с нового IP»."),
        ("5. Написание фрагмента кода", "Напиши компактную функцию на Python с использованием модуля ipaddress, проверяющую, содержит ли переданная строка корректный IPv4-адрес."),
    ]

    for title, prompt in tests:
        print(f" -> {title}...")
        res = query_llm(prompt, temperature=0.2)
        print(f"    Готово за {res['elapsed_sec']} с ({res['completion_tokens']} ток., {res['tokens_per_sec']} ток/с)")
        md_lines.append(f"### {title}\n**Запрос:** {prompt}\n\n**Ответ ({res['elapsed_sec']} с, {res['tokens_per_sec']} ток/с):**\n\n{res['text']}\n\n---\n")


def run_benchmark(tag: str = "model_A"):
    """Задание 4: Измерение производительности (5 прогонов одного запроса)."""
    print("\n=== [2/4] Бенчмарк производительности (5 прогонов) ===")
    bench_prompt = "Объясни принцип наименьших привилегий в информационной безопасности и приведи 3 практических примера его применения."
    csv_path = f"results/benchmark_{tag}.csv"

    rows = []
    for i in range(1, 6):
        run_type = "Первый запуск" if i == 1 else "Повторный запуск"
        res = query_llm(bench_prompt, temperature=0.2, max_tokens=300)
        print(f" Прогон {i} ({run_type}): {res['elapsed_sec']} с | {res['completion_tokens']} ток. | {res['tokens_per_sec']} ток/с")
        rows.append({
            "run_num": i,
            "run_type": run_type,
            "elapsed_sec": res["elapsed_sec"],
            "completion_tokens": res["completion_tokens"],
            "tokens_per_sec": res["tokens_per_sec"],
        })

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["run_num", "run_type", "elapsed_sec", "completion_tokens", "tokens_per_sec"])
        writer.writeheader()
        writer.writerows(rows)

    repeat_times = [r["elapsed_sec"] for r in rows[1:]]
    repeat_tps = [r["tokens_per_sec"] for r in rows[1:]]
    avg_time = sum(repeat_times) / len(repeat_times)
    avg_tps = sum(repeat_tps) / len(repeat_tps)
    print(f" Среднее по повторным (2–5): {avg_time:.3f} с | {avg_tps:.2f} ток/с. Сохранено в {csv_path}")


def run_temperature_experiment(md_lines: list):
    """Задание 6: Влияние температуры генерации."""
    print("\n=== [3/4] Эксперимент с температурой генерации ===")
    md_lines.append("## 2. Влияние параметров генерации — температура (Задание 6)\n")
    creative_prompt = "Придумай короткий сценарий фишинговой атаки на сотрудника отдела кадров и 3 неочевидных признака, по которым аналитик SOC может её выявить."

    for temp, label in [(0.1, "Низкая (0.1)"), (0.7, "Средняя (0.7)"), (1.3, "Высокая (1.3)")]:
        print(f" -> Температура {label}...")
        res = query_llm(creative_prompt, temperature=temp, max_tokens=350)
        md_lines.append(f"### Температура: {label}\n**Время:** {res['elapsed_sec']} с | **Скорость:** {res['tokens_per_sec']} ток/с\n\n{res['text']}\n\n---\n")


def run_individual_soc_prototype(md_lines: list):
    """Задание 8: Индивидуальное задание — локальный SOC-ассистент классификации событий."""
    print("\n=== [4/4] Индивидуальное задание: SOC-прототип триажа событий ===")
    md_lines.append("## 3. Индивидуальное задание: Локальный SOC-ассистент триажа событий ИБ (Задание 8)\n")

    sys_prompt = (
        "Ты — локальный ИИ-помощник аналитика SOC (1-я линия). "
        "Твоя задача — анализировать сырые события из SIEM/журналов и возвращать СТРОГО валидный JSON "
        "с полями: event_type, severity (low/medium/high/critical), mitre_tactic, summary, containment_steps (список из 3 шагов)."
    )

    events = [
        "2026-04-12 03:14:22 | Host: DC-01 | User: svc_backup | EventID 4624 (Logon Type 10) from SrcIP 10.45.12.99; followed by lsass.exe memory dump attempt by rundll32.exe",
        "2026-04-12 11:05:10 | Host: WS-HR-14 | User: a.ivanova | Outbound DNS queries to 450 unique subdomains of x9z-update.net within 60 seconds (TXT records)",
    ]

    for idx, ev in enumerate(events, 1):
        print(f" -> Анализ события SOC #{idx}...")
        res = query_llm(f"Проанализируй событие безопасности:\n{ev}", system_prompt=sys_prompt, temperature=0.1, max_tokens=400)
        md_lines.append(f"### Событие SOC #{idx}\n**Входной лог:** `{ev}`\n\n**JSON-ответ модели ({res['elapsed_sec']} с):**\n```json\n{res['text']}\n```\n\n")


if __name__ == "__main__":
    report_md = []
    run_test_suite(report_md)
    run_benchmark(tag=MODEL_NAME.replace("/", "_"))
    run_temperature_experiment(report_md)
    run_individual_soc_prototype(report_md)

    out_md = f"results/examples_{MODEL_NAME.replace('/', '_')}.md"
    with open(out_md, "w", encoding="utf-8") as f:
        f.writelines(report_md)

    print(f"\nГотово! Полный лог ответов сохранён в {out_md}")