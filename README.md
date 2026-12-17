# Практический искусственный интеллект — СибАДИ

Лабораторные работы по дисциплине «Практический искусственный интеллект»,
4 курс, СибАДИ, группа БИ-23Э1.

Все работы выполняются локально через **LM Studio** (OpenAI-совместимый API
по адресу `http://127.0.0.1:1234/v1`). Ключ для LM Studio — фиктивный (`lm-studio`),
так как сервер локальный и не требует аутентификации.

## Состав репозитория

| Папка | Работа | Модели | Отчёт | Код |
|-------|--------|--------|-------|-----|
| `lab_01_first_api/` | ЛР № 1. Первое знакомство с LLM через API | `phi-4-mini`, `gemma-3n-e4b` | ✅ DOCX | ✅ |
| `lab_02_configuration/` | ЛР № 2. Параметры генерации LLM | `qwen2.5-vl-3b-instruct` | ✅ DOCX | ✅ |
| `lab_03_prompt_design/` | ЛР № 3. Проектирование промптов | `gemma-3n-e4b` | ✅ DOCX | ✅ |
| `lab_04_quality_benchmark/` | ЛР № 4. Оценка качества LLM | `qwen2.5-vl-3b` (A), `phi-4-mini` (B), `gemma-3n-e4b` (judge) | ✅ DOCX/PDF | ✅ |
| `lab_05/` | ЛР № 5. Развёртывание и исследование локальной LLM | `phi-4-mini-instruct`, `llama-3.2-3b-instruct` | ✅ DOCX | ✅ |
| `lab_06/` | ЛР № 6. Сравнение LLM | *(уточнить по материалам ЛР6)* | ✅ DOCX | ✅ |
| `lab_07-semantic-search/` | ЛР № 7. Эмбеддинги и семантический поиск | *(уточнить по материалам ЛР7)* | ✅ DOCX | ✅ |
| `lab_08_rag/` | ЛР № 8. Построение RAG-системы | `phi-4-mini` + `MiniLM` | ✅ DOCX | ✅ |
| `lab_09_rag_optimization/` | ЛР № 9. Оптимизация RAG: chunk/overlap/top-k/hybrid | `MiniLM` + `TF-IDF` | ✅ DOCX | ✅ |
| `lab_10_tool_calling/` | ЛР № 10. Tool Calling | `phi-4-mini` | ✅ DOCX | ✅ |

## Аппаратная конфигурация

| Параметр | Значение |
|----------|----------|
| CPU | AMD Ryzen 5 5600H (6 ядер / 12 потоков) |
| RAM | 16 ГБ DDR4-3200 |
| GPU | AMD Radeon RX 6600M, 8 ГБ GDDR6 |
| ОС | Windows 11 |
| Python | 3.13 |
| Локальный сервер | LM Studio (бэкенд Vulkan для AMD GPU) |

## Установка

```bash
# 1. Клонировать репозиторий
git clone https://github.com/<username>/prakticheskii_ii.git
cd prakticheskii_ii

# 2. Создать виртуальное окружение
python -m venv .venv
.venv\Scripts\activate         # Windows
source .venv/bin/activate      # Linux/macOS

# 3. Установить общие зависимости
pip install openai python-dotenv

# Для ЛР2/ЛР4 дополнительно:
pip install pandas matplotlib
```

## Подготовка LM Studio

1. Установить [LM Studio](https://lmstudio.ai/)
2. Вкладка **Search** → найти и загрузить нужные модели:
   - `phi-4-mini-instruct` (GGUF, Q4_K_M)
   - `google/gemma-3n-e4b` (GGUF)
   - `qwen2.5-vl-3b-instruct` (GGUF)
3. Вкладка **Developer** → **Start Server**
4. Убедиться, что сервер доступен по адресу `http://127.0.0.1:1234/v1`

## Запуск каждой лабы

```bash
# ЛР1
cd lab_01_first_api
python lab01.py

# ЛР2 — этапы: baseline, system, temperature, length, practical, top_p, summary
cd lab_02_configuration
python lab02.py --stage all
# или по этапам:
python lab02.py --stage temperature
python lab02.py --stage summary

# ЛР3 — прогон 10 тестов × 3 версии промптов
cd lab_03_prompt_design
python lab03.py

# ЛР4 — прогон по двум моделям и судье
cd lab_04_quality_benchmark
python lab04.py run     --model qwen2.5-vl-3b-instruct  --tag A
python lab04.py repeats --model qwen2.5-vl-3b-instruct  --tag A
python lab04.py run     --model phi-4-mini-instruct     --tag B
python lab04.py repeats --model phi-4-mini-instruct     --tag B
python lab04.py manual
python lab04.py judge   --model google/gemma-3n-e4b
python lab04.py summary

# ЛР8 — RAG-конвейер (нужен LM Studio + sentence-transformers)
cd lab_08_rag
pip install -r requirements.txt
python src/rag.py --question "Какая минимальная длина пароля?"
python src/evaluate.py            # полный прогон на 18 вопросах

# ЛР9 — оптимизация RAG: 8 конфигураций (chunk/overlap/top-k/hybrid)
cd lab_09_rag_optimization
python src/evaluate.py             # все 8 конфигов
python src/evaluate.py --experiment hybrid  # один эксперимент

# ЛР10 — Tool Calling: 3 инструмента + 12 тестов диспетчера
cd lab_10_tool_calling
python tests/test_dispatch.py      # тесты без LLM (12 тестов)
python src/lab10_demo.py --test    # 8 тестовых сценариев с LLM
python src/lab10_demo.py           # интерактивный режим
```

## Безопасность

- Все тестовые данные **синтетические**: вымышленные имена, IP-адреса из RFC1918,
  номера инцидентов — примеры для учебных задач.
- Файл `.env` с реальными ключами исключён из Git через `.gitignore`.
- Для LM Studio API-ключ фиктивный (`lm-studio`) — это не секрет.
- В репозитории нет персональных данных, паролей, токенов, коммерческой тайны.
- В ЛР8–10 используются только учебные сценарии SOC; внешние системы не вызываются.
- В ЛР10 диспетчер проверяет все аргументы серверно, не полагаясь на JSON Schema модели.

## Что нужно для ЛР8–10

Эти лабы требуют больше подготовки, чем ЛР1–4:

1. **sentence-transformers** для эмбеддингов (ЛР8, ЛР9) — на первый запуск скачает
   ~470 МБ модели `paraphrase-multilingual-MiniLM-L12-v2`.
2. **LM Studio** с загруженной `phi-4-mini-instruct` — для генерации ответов (ЛР8, ЛР10).
3. **Поддержка tools** в LM Studio — для ЛР10. Если `tool_calls` пустой, попробуйте
   другую модель или обновите LM Studio.
4. **Прогон** — после запуска `python src/evaluate.py` в `results/` появятся
   `runs.jsonl` и `summary.csv`. Эти файлы нужны для отчётов.

После прогона пришли мне содержимое `results/summary.csv` (или весь `runs.jsonl`),
и я подготовлю отчёты DOCX/PDF с реальными цифрами.

## Автор

Михайлов А.М., группа БИ-23Э1, СибАДИ.
Преподаватель: Мазур В. А.
Омск, 2026.
