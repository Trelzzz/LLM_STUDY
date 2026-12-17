#!/usr/bin/env python3
"""
ЛР № 2. Параметры генерации и конфигурация LLM (СибАДИ).

Запуск:
    python lab02.py --stage all            # всё подряд
    python lab02.py --stage temperature    # один этап
    python lab02.py --stage summary        # только пересчитать сводку

Этапы: baseline, system, temperature, length, practical, top_p (доп.), summary.
Результаты: results.csv, results.json, summary.md, scoring_template.csv
"""
import argparse
import csv
import difflib
import json
import os
import re
import time
from collections import defaultdict
from itertools import combinations
from statistics import mean

from openai import BadRequestError, OpenAI

try:
    from dotenv import load_dotenv
    load_dotenv()  # .env необязателен
except ImportError:
    pass

API_KEY = os.getenv("LLM_API_KEY", "lm-studio")  # для LM Studio ключ фиктивный
BASE_URL = os.getenv("LLM_BASE_URL", "http://127.0.0.1:1234/v1")
# ТОЧНОЕ имя модели с вкладки Developer в LM Studio:
MODEL = os.getenv("LLM_MODEL", "qwen2.5-vl-3b-instruct")
# Если у модели параметр называется max_completion_tokens — задайте в .env
LIMIT_PARAM = os.getenv("LLM_LIMIT_PARAM", "max_tokens")

RESULTS_JSON = "results.json"
RESULTS_CSV = "results.csv"
FIELDS = ["model", "experiment", "system_id", "prompt_id", "temperature", "top_p",
          "limit_param", "limit", "repeat", "latency_s", "prompt_tokens",
          "completion_tokens", "finish_reason", "dropped_params", "answer", "error"]

# ---------------------------------------------------------------- данные
SECURITY_EVENT = ("Событие: в 03:17 зафиксировано 25 неудачных попыток входа в учётную запись "
                  "admin с одного IP, после чего произошёл успешный вход. Проанализируй ситуацию.")

SYSTEMS = {
    "sys_01": "Отвечай на запрос пользователя.",
    "sys_02": ("Ты ассистент аналитика ИБ. Отвечай не более чем в 5 пунктах. "
               "Для каждого пункта укажи риск и рекомендуемое действие."),
    "sys_03": ("Ты ассистент аналитика ИБ. Не выдумывай недостающие данные. "
               "Явно отделяй факты от предположений. "
               "Ответ верни в формате: Факты / Гипотезы / Действия."),
}

BASELINE_PROMPTS = {
    "q1": "Объясни простыми словами, что такое SQL-инъекция.",
    "q2": "Назови три отличия симметричного шифрования от асимметричного.",
    "q3": SECURITY_EVENT,
}

NAMES_PROMPT = ("Предложи пять названий сервиса для автоматического анализа журналов событий "
                "информационной безопасности. Для каждого названия дай пояснение в одном предложении.")

RAG_PROMPT = ("Объясни студенту 4 курса архитектуру RAG-системы: ingestion, chunking, embeddings, "
              "vector database, retrieval, prompt construction и generation. "
              "Для каждого этапа укажи его назначение и одну типичную ошибку.")

# Сценарий этапа 5: первичный анализ события ИБ (только синтетические данные!)
PRACTICAL = {
    "system": ("Ты ассистент аналитика ИБ. Работай только с данными из запроса, ничего не выдумывай. "
               "Ответ строго в формате трёх разделов: Факты / Гипотезы / Действия. "
               "В каждом разделе не более 4 пунктов, каждый пункт — одно предложение. "
               "Если данных недостаточно — напиши об этом в разделе Гипотезы."),
    "temperature": 0.2,
    "limit": 400,
}
PRACTICAL_EVENTS = {
    "ev1": SECURITY_EVENT,
    "ev2": "Событие: пользователь user17 скачал 4 ГБ данных из файлового хранилища в 02:40, "
           "обычно он скачивает до 50 МБ в рабочее время.",
    "ev3": "Событие: с рабочей станции WS-12 выполнено обращение к домену, "
           "записанному в списке известных C2-серверов. Других данных нет.",
}

# ---------------------------------------------------------------- состояние
RESULTS = []
UNSUPPORTED = set()
client = None


def load_results():
    if os.path.exists(RESULTS_JSON):
        with open(RESULTS_JSON, encoding="utf-8") as f:
            RESULTS.extend(json.load(f))


def save_results():
    for r in RESULTS:  # ИБ: ключ не должен попасть в файлы
        if API_KEY and r.get("answer"):
            r["answer"] = r["answer"].replace(API_KEY, "[REDACTED]")
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=2)
    with open(RESULTS_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(RESULTS)


def drop_experiment(name):
    RESULTS[:] = [r for r in RESULTS if r["experiment"] != name]


def log_unsupported(param, message, decision):
    RESULTS.append({"model": MODEL, "experiment": "unsupported_param", "system_id": param,
                    "answer": None, "error": message[:500], "dropped_params": decision})
    print(f"  ! параметр {param} не поддерживается: {message[:150]}  → {decision}")


# ---------------------------------------------------------------- вызов модели
def ask(prompt, system, **cfg):
    """cfg: temperature, top_p, limit, seed. Неподдерживаемые параметры
    не скрываются, а фиксируются отдельной записью в результатах."""
    global LIMIT_PARAM
    while True:
        sampling = {"temperature": cfg.get("temperature"), "top_p": cfg.get("top_p"),
                    "seed": cfg.get("seed")}
        if cfg.get("limit") is not None:
            sampling[LIMIT_PARAM] = cfg["limit"]
        kwargs = {"model": MODEL,
                  "messages": [{"role": "system", "content": system},
                               {"role": "user", "content": prompt}]}
        kwargs.update({k: v for k, v in sampling.items()
                       if v is not None and k not in UNSUPPORTED})
        started = time.perf_counter()
        try:
            resp = client.chat.completions.create(**kwargs)
        except BadRequestError as e:
            msg = str(e)
            if LIMIT_PARAM == "max_tokens" and "max_completion_tokens" in msg and cfg.get("limit"):
                log_unsupported("max_tokens", msg, "переключаюсь на max_completion_tokens")
                LIMIT_PARAM = "max_completion_tokens"
                continue
            bad = [k for k, v in sampling.items()
                   if v is not None and k not in UNSUPPORTED and k in msg]
            if not bad:
                return {"answer": None, "error": f"BadRequest: {msg[:500]}"}
            for k in bad:
                UNSUPPORTED.add(k)
                log_unsupported(k, msg, "параметр убран, эксперимент продолжен")
            continue
        except Exception as e:  # сеть, лимиты, авторизация
            return {"answer": None, "error": f"{type(e).__name__}: {str(e)[:300]}"}
        latency = time.perf_counter() - started
        ch = resp.choices[0]
        usage = getattr(resp, "usage", None)
        return {"answer": ch.message.content or "", "error": None,
                "latency_s": round(latency, 3), "finish_reason": ch.finish_reason,
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None)}


def run(experiment, system_id, prompt_id, system, prompt, repeat=1, **cfg):
    out = ask(prompt, system, **cfg)
    rec = {"model": MODEL, "experiment": experiment, "system_id": system_id,
           "prompt_id": prompt_id, "temperature": cfg.get("temperature"),
           "top_p": cfg.get("top_p"), "limit_param": LIMIT_PARAM if cfg.get("limit") else None,
           "limit": cfg.get("limit"), "repeat": repeat,
           "dropped_params": ",".join(sorted(UNSUPPORTED)), **out}
    RESULTS.append(rec)
    save_results()
    status = f"ERR {out['error'][:80]}" if out["error"] else f"{out.get('latency_s')} c, {out.get('completion_tokens')} ток."
    print(f"  [{experiment}] {system_id}/{prompt_id} t={cfg.get('temperature')} "
          f"lim={cfg.get('limit')} #{repeat}: {status}")
    return rec


# ---------------------------------------------------------------- этапы
def stage_baseline(a):
    drop_experiment("baseline")
    for pid, p in BASELINE_PROMPTS.items():
        run("baseline", "default", pid, "Ты полезный ассистент.", p)


def stage_system(a):
    drop_experiment("system")
    for sid, s in SYSTEMS.items():
        for i in range(1, a.system_repeats + 1):
            run("system", sid, "event", s, SECURITY_EVENT, i)


def stage_temperature(a):
    drop_experiment("temperature")
    for t in a.temps:
        for i in range(1, a.repeats + 1):
            run("temperature", "sys_names", "names", "Отвечай на русском языке.",
                NAMES_PROMPT, i, temperature=t)


def stage_length(a):
    drop_experiment("length")
    for lim in a.limits:
        run("length", "sys_rag", "rag", "Отвечай на русском языке.", RAG_PROMPT, 1, limit=lim)


def stage_practical(a):
    drop_experiment("practical")
    for eid, ev in PRACTICAL_EVENTS.items():
        for i in range(1, a.repeats + 1):
            run("practical", "sys_practical", eid, PRACTICAL["system"], ev, i,
                temperature=PRACTICAL["temperature"], limit=PRACTICAL["limit"])


def stage_top_p(a):
    drop_experiment("top_p")
    for p in (0.1, 0.5, 1.0):
        for i in range(1, a.repeats + 1):
            run("top_p", "sys_names", "names", "Отвечай на русском языке.",
                NAMES_PROMPT, i, temperature=a.top_p_temp, top_p=p)


# ---------------------------------------------------------------- метрики
def norm(t):
    return " ".join((t or "").lower().split())


def similarity(texts):
    pairs = list(combinations(texts, 2))
    if not pairs:
        return None
    return mean(difflib.SequenceMatcher(None, a, b).ratio() for a, b in pairs)


def items_count(t):
    return len(re.findall(r"(?m)^\s*(?:\d+[.)]|[-•*])\s+", t or ""))


def has_fhd(t):
    t = t or ""
    return all(w in t for w in ("Факты", "Гипотезы", "Действия"))


def fmt(x, d=2):
    return "—" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def ok(rows):
    return [r for r in rows if not r.get("error") and r.get("answer") is not None]


def stage_summary(a=None):
    out = [f"# Сводка по результатам\n\nМодель: `{MODEL}`\n"]
    by = defaultdict(list)
    for r in RESULTS:
        by[r["experiment"]].append(r)

    if by.get("unsupported_param"):
        out.append("## Неподдерживаемые параметры\n")
        out.append(table(["Параметр", "Сообщение API", "Решение"],
                         [(r["system_id"], (r["error"] or "").replace("\n", " ")[:200],
                           r["dropped_params"]) for r in by["unsupported_param"]]))

    if by.get("baseline"):
        out.append("\n## Этап 1. Базовая конфигурация\n")
        out.append(table(["Запрос", "Время, с", "Токены (вх/вых)", "finish", "Ошибка"],
                         [(r["prompt_id"], fmt(r.get("latency_s")),
                           f"{r.get('prompt_tokens')}/{r.get('completion_tokens')}",
                           r.get("finish_reason"), r.get("error") or "") for r in by["baseline"]]))

    if by.get("system"):
        out.append("\n## Этап 2 (табл. 10.1). System prompt\n")
        rows = []
        for r in by["system"]:
            t = r.get("answer")
            rows.append((r["system_id"], fmt(r.get("latency_s")), items_count(t),
                         "да" if has_fhd(t) else "нет", len(t or ""), r.get("completion_tokens")))
        out.append(table(["System", "Время, с", "Пунктов", "Факты/Гипотезы/Действия",
                          "Символов", "Токенов"], rows))

    if by.get("temperature"):
        out.append("\n## Этап 3. Temperature\n")
        g = defaultdict(list)
        for r in by["temperature"]:
            g[r["temperature"]].append(r)
        rows = []
        for t, rs in g.items():
            good = ok(rs)
            texts = [norm(r["answer"]) for r in good]
            rows.append((t, len(rs), len(set(texts)), fmt(similarity(texts)),
                         fmt(mean(r["latency_s"] for r in good) if good else None),
                         fmt(mean(r["completion_tokens"] for r in good
                                  if r.get("completion_tokens")) if good else None, 0),
                         len(rs) - len(good)))
        out.append(table(["Temperature", "Повторы", "Уникальных", "Ср. сходство (0–1)",
                          "Ср. задержка, с", "Ср. токенов", "Ошибок"], rows))

    if by.get("length"):
        out.append("\n## Этап 4. Ограничение длины\n")
        rows = [(r["limit"], r.get("finish_reason"), r.get("completion_tokens"),
                 len(r.get("answer") or ""), fmt(r.get("latency_s")), r.get("error") or "")
                for r in by["length"]]
        out.append(table(["Лимит", "finish_reason", "Токенов", "Символов", "Время, с", "Ошибка"], rows))
        out.append("\n`finish_reason = length` означает, что ответ оборван из-за лимита.")

    if by.get("practical"):
        out.append("\n## Этап 5. Практическая конфигурация\n")
        g = defaultdict(list)
        for r in by["practical"]:
            g[r["prompt_id"]].append(r)
        rows = []
        for eid, rs in g.items():
            good = ok(rs)
            fhd = sum(has_fhd(r["answer"]) for r in good)
            cut = sum(r.get("finish_reason") == "length" for r in good)
            rows.append((eid, len(rs), f"{fhd}/{len(good)}", cut,
                         fmt(similarity([norm(r['answer']) for r in good])),
                         fmt(mean(r["latency_s"] for r in good) if good else None)))
        out.append(table(["Событие", "Повторы", "Формат Ф/Г/Д соблюдён", "Обрывов",
                          "Сходство", "Ср. время, с"], rows))

    if by.get("top_p"):
        out.append("\n## Доп. задание: top_p\n")
        g = defaultdict(list)
        for r in by["top_p"]:
            g[r["top_p"]].append(r)
        rows = []
        for p, rs in g.items():
            texts = [norm(r["answer"]) for r in ok(rs)]
            rows.append((p, len(rs), len(set(texts)), fmt(similarity(texts))))
        out.append(table(["top_p", "Повторы", "Уникальных", "Ср. сходство"], rows))

    text = "\n".join(out) + "\n"
    with open("summary.md", "w", encoding="utf-8") as f:
        f.write(text)
    # шаблон для ручной оценки по шкале 0–2 (раздел 9 методички)
    with open("scoring_template.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "system_id", "prompt_id", "temperature", "limit", "repeat",
                    "correctness_0_2", "instruction_0_2", "format_0_2", "brevity_0_2",
                    "stability_0_2", "comment"])
        for r in RESULTS:
            if r["experiment"] not in ("unsupported_param", "baseline") and not r.get("error"):
                w.writerow([r["experiment"], r["system_id"], r["prompt_id"], r.get("temperature"),
                            r.get("limit"), r.get("repeat"), "", "", "", "", "", ""])
    print("\n" + text)
    print("Файлы: summary.md, scoring_template.csv, results.csv, results.json")


# ---------------------------------------------------------------- main
STAGES = {"baseline": stage_baseline, "system": stage_system, "temperature": stage_temperature,
          "length": stage_length, "practical": stage_practical, "top_p": stage_top_p}


def main():
    global client
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["all", *STAGES, "summary"])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--system-repeats", type=int, default=1, dest="system_repeats")
    ap.add_argument("--temps", default="0,0.3,0.7,1.0")
    ap.add_argument("--limits", default="50,300,1500")
    ap.add_argument("--top-p-temp", type=float, default=0.7, dest="top_p_temp",
                    help="фиксированная temperature для эксперимента top_p")
    a = ap.parse_args()
    a.temps = [float(x) for x in a.temps.split(",")]
    a.limits = [int(x) for x in a.limits.split(",")]

    load_results()
    if a.stage != "summary":
        if not (API_KEY and MODEL):
            raise SystemExit("Не заданы ключ или модель")
        client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=300, max_retries=0)
        todo = list(STAGES) if a.stage == "all" else [a.stage]
        if a.stage == "all":
            todo.remove("top_p")  # дополнительное задание — по явному запросу
        for name in todo:
            print(f"\n=== Этап: {name} ===")
            STAGES[name](a)
    save_results()
    stage_summary()


if __name__ == "__main__":
    main()