
import csv
import time
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:1234/v1",
    api_key="lm-studio",
    timeout=120,
    max_retries=0
)

MODELS = [
    "phi-4-mini-instruct",
    "google/gemma-3n-e4b"
]

QUESTIONS = [
    ("Объяснение", "Объясни overfitting в машинном обучении. До 100 слов, приведи пример."),
    ("Классификация", "Пользователь меняет id=15 на id=16 и получает чужие данные. Назови тип уязвимости одним словом."),
    ("Суммаризация", "Суммируй в одном предложении: MFA требует два или более независимых подтверждения личности, например пароль и одноразовый код."),
    ("JSON", 'Извлеки данные: сервер srv-01, IP 192.168.1.25, ОС Linux, статус активен. Верни только JSON: server, ip, os, status.'),
    ("C++ код", "Напиши функцию C++, принимающую vector<int> и возвращающую второе по величине уникальное число. Если его нет, верни std::nullopt."),
    ("Отладка C++", "Исправь код: int numbers[] = {1,2,3,4}; cout << numbers[4]; Объясни ошибку."),
    ("Логика", "Все серверы отдела A работают на Linux. Сервер X работает на Linux. Следует ли, что X относится к A? Ответь да или нет и объясни."),
    ("ИБ", "Назови три меры защиты от фишинга. До 12 слов на каждую."),
    ("Деловой текст", "Напиши нейтральное сообщение сотруднику о необходимости сменить пароль по плановому требованию безопасности. До 60 слов."),
    ("Формат", "Назови 4 преимущества локального запуска LLM. Ровно 4 строки, каждая начинается с -, до 8 слов в строке.")
]

with open("results.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["model", "number", "type", "seconds", "answer", "error"])

    for model in MODELS:
        for i, (kind, question) in enumerate(QUESTIONS, 1):
            start = time.perf_counter()
            answer, error = "", ""

            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": "Отвечай точно и по существу."},
                        {"role": "user", "content": question}
                    ],
                    temperature=0.2,
                    max_tokens=500
                )

                if response and response.choices:
                    answer = response.choices[0].message.content or ""
                    if not answer:
                        error = "Модель вернула пустой текст"
                else:
                    error = "Ответ не содержит choices"

            except Exception as e:
                error = f"{type(e).__name__}: {e}"

            seconds = round(time.perf_counter() - start, 2)
            writer.writerow([model, i, kind, seconds, answer, error])
            f.flush()

            status = "OK" if not error else f"ОШИБКА: {error}"
            print(f"{model} | {i}/10 | {kind} | {seconds} сек. | {status}", flush=True)
            time.sleep(2)

print("Готово! Результаты: results.csv")

