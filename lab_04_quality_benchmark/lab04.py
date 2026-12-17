#!/usr/bin/env python3
"""
ЛР № 4. Оценка качества LLM: мини-бенчмарк классификации событий ИБ.

Порядок запуска (LM Studio, модель должна быть загружена):
  python lab04.py run     --model <имя_модели_A> --tag A
  python lab04.py repeats --model <имя_модели_A> --tag A
  python lab04.py run     --model <имя_модели_B> --tag B
  python lab04.py repeats --model <имя_модели_B> --tag B
  python lab04.py manual                      # шаблон ручной оценки -> manual_scoring.csv
  python lab04.py judge   --model <модель_судья>
  python lab04.py summary                     # summary.md + metrics.json
"""
import argparse
import csv
import datetime
import glob
import json
import os
import re
import statistics
import time
from collections import defaultdict

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
from openai import OpenAI

API_KEY = os.getenv("LLM_API_KEY", "lm-studio")  # для LM Studio ключ фиктивный
BASE_URL = os.getenv("LLM_BASE_URL", "http://127.0.0.1:1234/v1")

# ---- фиксированная конфигурация эксперимента (не менять между прогонами!) ----
PROMPT_VERSION = "v1"
TEMPERATURE = 0.2
MAX_TOKENS = 300
LABELS = ("normal", "suspicious")
SYSTEM_PROMPT = (
    "Ты ассистент аналитика информационной безопасности. Классифицируй событие.\n"
    "Правило: label = suspicious, если в событии есть признак возможной компрометации, "
    "утечки данных или вредоносной активности и в тексте НЕТ подтверждённого штатного "
    "объяснения (заявка, согласованные работы, список разрешённых адресов, подтверждение). "
    "Иначе label = normal.\n"
    "Используй только текст события, ничего не выдумывай.\n"
    'Верни ТОЛЬКО JSON без пояснений вокруг: {"label": "normal" или "suspicious", '
    '"confidence": число от 0 до 1, "reason": "одно-два предложения на русском"}.'
)
MANUAL_IDS = [2, 3, 12, 13, 16, 17, 21, 22, 25, 26]  # 5 suspicious + 5 normal
CRITERIA_MANUAL = ["correctness", "completeness", "instruction", "relevance"]
CRITERIA_JUDGE = ["factual_correctness", "completeness", "instruction_following", "relevance"]
RUN_FIELDS = ["tag", "model", "run", "prompt_version", "temperature", "max_tokens", "date",
              "id", "difficulty", "expected", "predicted", "confidence", "reason",
              "format_ok", "format_note", "latency_s", "input_tokens", "output_tokens",
              "finish_reason", "error", "raw"]

JUDGE_SYSTEM = (
    "Ты независимый оценщик. Оцени ответ только по данным задачи.\n"
    "Не учитывай красоту формулировок, если это не входит в критерии.\n"
    "Критерии (0–2):\n"
    "- factual_correctness: 0 — есть выдуманные факты; 1 — есть неточности; "
    "2 — факты подтверждаются входными данными\n"
    "- completeness: 0 — ключевые элементы пропущены; 1 — учтена часть; 2 — учтено всё существенное\n"
    "- instruction_following: 0 — формат/ограничения нарушены; 1 — мелкие нарушения; 2 — соблюдено полностью\n"
    "- relevance: 0 — ответ не по задаче; 1 — есть лишнее; 2 — ответ сфокусирован\n"
    'Верни только JSON: {"factual_correctness":0,"completeness":0,"instruction_following":0,'
    '"relevance":0,"basis":"кратко основание каждой оценки"}'
)


# ------------------------------------------------------------------ утилиты
def make_client():
    return OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=300, max_retries=0)


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_tests():
    rows = read_csv("tests.csv")
    for r in rows:
        r["id"] = int(r["id"])
    return rows


def parse_answer(text):
    """Возвращает (объект|None, format_ok, примечание).
    Строгий формат: чистый JSON (обёртка ```json допускается).
    Если вокруг JSON есть лишний текст, метка всё равно извлекается,
    но format_ok = False — формат и качество классификации учитываются отдельно."""
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.I).strip()

    def validate(obj):
        if not isinstance(obj, dict):
            return None, "not_object"
        label = str(obj.get("label", "")).strip().lower()
        if label not in LABELS:
            return None, "bad_label"
        conf = obj.get("confidence")
        if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not 0 <= conf <= 1:
            return None, "bad_confidence"
        reason = obj.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            return None, "bad_reason"
        return {"label": label, "confidence": float(conf), "reason": reason.strip()}, None

    try:
        obj, err = validate(json.loads(t))
        return (obj, True, "") if obj else (None, False, err)
    except Exception:
        pass
    m = re.search(r"\{.*\}", t, flags=re.S)
    if m:
        try:
            obj, err = validate(json.loads(m.group(0)))
            if obj:
                return obj, False, "extra_text_around_json"
        except Exception:
            pass
    return None, False, "invalid_json"


def call_model(client, model, system, user, temperature=TEMPERATURE, max_tokens=MAX_TOKENS):
    started = time.perf_counter()
    try:
        resp = client.chat.completions.create(
            model=model, temperature=temperature, max_tokens=max_tokens,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    except Exception as e:
        return {"raw": "", "latency": time.perf_counter() - started, "in": None, "out": None,
                "finish": None, "error": f"{type(e).__name__}: {str(e)[:300]}"}
    usage = getattr(resp, "usage", None)
    return {"raw": resp.choices[0].message.content or "", "latency": time.perf_counter() - started,
            "in": getattr(usage, "prompt_tokens", None), "out": getattr(usage, "completion_tokens", None),
            "finish": resp.choices[0].finish_reason, "error": None}


def run_set(model, tag, tests, run_numbers, out_path):
    client = make_client()
    date = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RUN_FIELDS)
        w.writeheader()
        for run_no in run_numbers:
            for t in tests:
                res = call_model(client, model, SYSTEM_PROMPT, f"Событие: {t['input']}")
                obj, fmt_ok, note = parse_answer(res["raw"])
                row = {"tag": tag, "model": model, "run": run_no, "prompt_version": PROMPT_VERSION,
                       "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS, "date": date,
                       "id": t["id"], "difficulty": t["difficulty"], "expected": t["expected_label"],
                       "predicted": obj["label"] if obj else "parse_error",
                       "confidence": obj["confidence"] if obj else "", "reason": obj["reason"] if obj else "",
                       "format_ok": fmt_ok, "format_note": note or (res["error"] or ""),
                       "latency_s": round(res["latency"], 3), "input_tokens": res["in"],
                       "output_tokens": res["out"], "finish_reason": res["finish"],
                       "error": res["error"], "raw": res["raw"]}
                w.writerow(row)
                f.flush()
                mark = "OK " if row["predicted"] == row["expected"] else "ERR"
                print(f"[{tag}] run{run_no} id={t['id']:>2} {mark} pred={row['predicted']:<11} "
                      f"exp={row['expected']:<10} fmt={fmt_ok} {row['latency_s']}s")


# ------------------------------------------------------------------ этапы
def cmd_run(a):
    run_set(a.model, a.tag, load_tests(), [1], f"results_{a.tag}.csv")
    print(f"\nГотово: results_{a.tag}.csv")


def choose_repeat_ids(tests):
    path = "repeat_ids.json"
    if os.path.exists(path):
        return json.load(open(path))
    rank = {"edge": 2, "hard": 1, "easy": 0}
    wrong = defaultdict(int)
    for p in glob.glob("results_*.csv"):
        for r in read_csv(p):
            if r["predicted"] != r["expected"]:
                wrong[int(r["id"])] += 1
    ids = sorted((t["id"] for t in tests),
                 key=lambda i: (-wrong[i], -rank[next(t["difficulty"] for t in tests if t["id"] == i)], i))[:5]
    json.dump(ids, open(path, "w"))
    return ids


def cmd_repeats(a):
    tests = load_tests()
    ids = choose_repeat_ids(tests)
    print("Примеры для повторов (одинаковые для обеих моделей):", ids)
    run_set(a.model, a.tag, [t for t in tests if t["id"] in ids], [2, 3, 4], f"repeats_{a.tag}.csv")


def cmd_manual(a):
    path = "manual_scoring.csv"
    if os.path.exists(path) and not a.force:
        raise SystemExit("manual_scoring.csv уже существует (чтобы не затереть вашу разметку). Используйте --force")
    rows = []
    for p in sorted(glob.glob("results_*.csv")):
        for r in read_csv(p):
            if int(r["id"]) in MANUAL_IDS:
                rows.append({"id": r["id"], "tag": r["tag"], "model": r["model"], "input": next(
                    t["input"] for t in load_tests() if t["id"] == int(r["id"])),
                    "expected": r["expected"], "predicted": r["predicted"], "reason": r["reason"],
                    "correctness": "", "completeness": "", "instruction": "", "relevance": "",
                    "hallucination": "", "comment": ""})
    rows.sort(key=lambda r: (int(r["id"]), r["tag"]))
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Создан {path}: заполните колонки correctness, completeness, instruction, relevance (0–2) "
          f"и hallucination (1 — есть выдуманный факт, 0 — нет).")


def cmd_judge(a):
    client = make_client()
    tests = {t["id"]: t for t in load_tests()}
    out = []
    for p in sorted(glob.glob("results_*.csv")):
        for r in read_csv(p):
            i = int(r["id"])
            if i not in MANUAL_IDS:
                continue
            user = (f"Задача для оцениваемой модели:\n{SYSTEM_PROMPT}\n\nВходное событие:\n{tests[i]['input']}\n\n"
                    f"Ответ модели:\n{r['raw']}")
            res = call_model(client, a.model, JUDGE_SYSTEM, user, temperature=0, max_tokens=400)
            scores = {}
            m = re.search(r"\{.*\}", res["raw"], flags=re.S)
            try:
                obj = json.loads(m.group(0)) if m else {}
                scores = {c: int(obj[c]) for c in CRITERIA_JUDGE}
                basis = str(obj.get("basis", ""))
            except Exception:
                basis = "PARSE_ERROR"
            out.append({"id": i, "tag": r["tag"], "judge_model": a.model, **{c: scores.get(c, "") for c in CRITERIA_JUDGE},
                        "basis": basis, "raw": res["raw"]})
            print(f"[judge] id={i} {r['tag']}: {scores or basis}")
    with open("judge_results.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print("Готово: judge_results.csv")


# ------------------------------------------------------------------ метрики
def pct(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def clf_metrics(rows):
    conf = {e: {"normal": 0, "suspicious": 0, "parse_error": 0} for e in LABELS}
    for r in rows:
        conf[r["expected"]][r["predicted"] if r["predicted"] in LABELS else "parse_error"] += 1
    tp = conf["suspicious"]["suspicious"]
    fn = sum(conf["suspicious"].values()) - tp
    fp = conf["normal"]["suspicious"]
    n = len(rows)
    acc = (conf["normal"]["normal"] + tp) / n
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    lat = [float(r["latency_s"]) for r in rows if not r["error"]]
    ins = [int(r["input_tokens"]) for r in rows if r["input_tokens"] not in ("", "None")]
    outs = [int(r["output_tokens"]) for r in rows if r["output_tokens"] not in ("", "None")]
    by_diff = {}
    for d in ("easy", "hard", "edge"):
        sub = [r for r in rows if r["difficulty"] == d]
        by_diff[d] = sum(r["predicted"] == r["expected"] for r in sub) / len(sub) if sub else None
    return {"n": n, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "confusion": conf,
            "format_compliance": sum(r["format_ok"] == "True" for r in rows) / n,
            "lat_mean": statistics.mean(lat) if lat else None, "lat_median": statistics.median(lat) if lat else None,
            "lat_p95": pct(lat, 0.95) if lat else None, "tokens_in": sum(ins), "tokens_out": sum(outs),
            "acc_by_difficulty": by_diff, "api_errors": sum(bool(r["error"]) for r in rows)}


def num(x):
    try:
        return float(str(x).replace(",", "."))
    except ValueError:
        return None


def manual_stats(tag):
    if not os.path.exists("manual_scoring.csv"):
        return None
    rows = [r for r in read_csv("manual_scoring.csv") if r["tag"] == tag
            and all(num(r[c]) is not None for c in CRITERIA_MANUAL)]
    if not rows:
        return None
    halluc = [r for r in rows if str(r["hallucination"]).strip() in ("0", "1", "да", "нет")]
    return {"n": len(rows),
            "mean_score": statistics.mean(sum(num(r[c]) for c in CRITERIA_MANUAL) for r in rows),
            "halluc_rate": (statistics.mean(1 if str(r["hallucination"]).strip() in ("1", "да") else 0
                                            for r in halluc) if halluc else None)}


def judge_vs_manual():
    if not (os.path.exists("manual_scoring.csv") and os.path.exists("judge_results.csv")):
        return None
    man = {(r["id"], r["tag"]): r for r in read_csv("manual_scoring.csv")
           if all(num(r[c]) is not None for c in CRITERIA_MANUAL)}
    diffs, per_tag = [], defaultdict(list)
    for j in read_csv("judge_results.csv"):
        m = man.get((j["id"], j["tag"]))
        if not m or any(num(j[c]) is None for c in CRITERIA_JUDGE):
            continue
        per_tag[j["tag"]].append(sum(num(j[c]) for c in CRITERIA_JUDGE))
        for cm, cj in zip(CRITERIA_MANUAL, CRITERIA_JUDGE):
            diffs.append(num(j[cj]) - num(m[cm]))
    if not diffs:
        return None
    return {"pairs": len(diffs) // 4, "exact": sum(d == 0 for d in diffs) / len(diffs),
            "mae": statistics.mean(abs(d) for d in diffs), "bias": statistics.mean(diffs),
            "judge_mean": {t: statistics.mean(v) for t, v in per_tag.items()}}


def stability(tag, main_rows):
    path = f"repeats_{tag}.csv"
    if not os.path.exists(path):
        return None
    rep = read_csv(path)
    ids = sorted({int(r["id"]) for r in rep})
    allr = [r for r in main_rows + rep if int(r["id"]) in ids]
    same_label = same_fmt = 0
    for i in ids:
        rs = [r for r in allr if int(r["id"]) == i]
        same_label += len({r["predicted"] for r in rs}) == 1
        same_fmt += all(r["format_ok"] == "True" for r in rs)
    return {"ids": ids, "runs_each": len(allr) // len(ids), "label_stable": same_label, "format_stable": same_fmt}


def f2(x, d=3):
    return "—" if x is None else f"{x:.{d}f}"


def best(a, b, higher=True):
    if a is None or b is None:
        return "—"
    if abs(a - b) < 1e-9:
        return "равно"
    return "A" if (a > b) == higher else "B"


def cmd_summary(a):
    tags = [p[len("results_"):-4] for p in sorted(glob.glob("results_*.csv"))]
    if len(tags) < 1:
        raise SystemExit("Нет results_*.csv — сначала выполните run")
    data = {t: read_csv(f"results_{t}.csv") for t in tags}
    M = {t: clf_metrics(data[t]) for t in tags}
    man = {t: manual_stats(t) for t in tags}
    jm = judge_vs_manual()
    first = data[tags[0]][0]
    L = ["# Сводка ЛР4", "",
         f"Версия промпта: `{first['prompt_version']}`, temperature {first['temperature']}, "
         f"max_tokens {first['max_tokens']}, дата: {first['date']}, примеров: {M[tags[0]]['n']}", ""]
    for t in tags:
        L.append(f"- Модель {t}: `{data[t][0]['model']}`")
    L += ["", "## Сводная таблица (раздел 9 методички)", ""]
    ta, tb = (tags + [None])[:2]
    A, B = M[ta], (M[tb] if tb else None)
    hdr = "| Показатель | Модель A | Модель B | Лучший результат |\n|---|---|---|---|"
    L.append(hdr)

    def row(name, ka, kb, higher=True, fmt=f2, ba=None, bb=None):
        va, vb = ka, kb
        L.append(f"| {name} | {fmt(va) if va is not None else '—'} | {fmt(vb) if vb is not None else '—'} | "
                 f"{best(ba if ba is not None else va, bb if bb is not None else vb, higher) if vb is not None else '—'} |")

    g = (lambda k: A[k]), (lambda k: B[k] if B else None)
    for name, k in [("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"), ("F1", "f1")]:
        row(name, g[0](k), g[1](k))
    row("Format compliance, %", A["format_compliance"] * 100, B["format_compliance"] * 100 if B else None,
        fmt=lambda x: f2(x, 1))
    ma, mb = man.get(ta), man.get(tb)
    def hr(m):
        return m["halluc_rate"] * 100 if m and m["halluc_rate"] is not None else None

    def ms(m):
        return m["mean_score"] if m else None
    row("Hallucination rate, %", hr(ma), hr(mb), higher=False, fmt=lambda x: f2(x, 1))
    row("Средняя ручная оценка / 8", ms(ma), ms(mb), fmt=lambda x: f2(x, 2))
    row("Средняя latency, с", A["lat_mean"], B["lat_mean"] if B else None, higher=False, fmt=lambda x: f2(x, 2))
    row("Медианная latency, с", A["lat_median"], B["lat_median"] if B else None, higher=False, fmt=lambda x: f2(x, 2))
    row("p95 latency, с", A["lat_p95"], B["lat_p95"] if B else None, higher=False, fmt=lambda x: f2(x, 2))
    L.append(f"| Входные токены | {A['tokens_in']} | {B['tokens_in'] if B else '—'} | — |")
    L.append(f"| Выходные токены | {A['tokens_out']} | {B['tokens_out'] if B else '—'} | — |")
    L.append("| Оценочная стоимость теста | 0 (локальный запуск, не рассчитывалась) | 0 (локальный запуск, не рассчитывалась) | — |")
    L += ["", "Hallucination rate и ручная оценка считаются по заполненному `manual_scoring.csv`; «—» значит, что файл ещё не заполнен.", ""]

    L += ["## Confusion matrix (строки — эталон, столбцы — ответ модели)", ""]
    for t in tags:
        c = M[t]["confusion"]
        L += [f"**Модель {t}** (`{data[t][0]['model']}`)", "",
              "| эталон \\ ответ | normal | suspicious | parse_error |", "|---|---|---|---|"]
        for e in LABELS:
            L.append(f"| {e} | {c[e]['normal']} | {c[e]['suspicious']} | {c[e]['parse_error']} |")
        d = M[t]["acc_by_difficulty"]
        L += ["", f"Accuracy по сложности: easy {f2(d['easy'], 2)}, hard {f2(d['hard'], 2)}, edge {f2(d['edge'], 2)}. "
                  f"Ошибок API: {M[t]['api_errors']}.", ""]

    L += ["## Примеры ошибок (первые 5 для каждой модели)", ""]
    for t in tags:
        errs = [r for r in data[t] if r["predicted"] != r["expected"]][:5]
        L.append(f"**Модель {t}**" + ("" if errs else ": ошибок нет"))
        for r in errs:
            L.append(f"- id {r['id']} ({r['difficulty']}): ожидалось {r['expected']}, получено {r['predicted']}. "
                     f"Объяснение модели: {r['reason'][:200] or r['raw'][:200]}")
        L.append("")

    L += ["## Устойчивость (повторные прогоны)", ""]
    for t in tags:
        s = stability(t, data[t])
        if s:
            L.append(f"- Модель {t}: примеры {s['ids']}, прогонов на пример: {s['runs_each']}; "
                     f"класс не менялся в {s['label_stable']} из {len(s['ids'])}, формат всегда корректен в "
                     f"{s['format_stable']} из {len(s['ids'])}.")
        else:
            L.append(f"- Модель {t}: repeats не запускался.")
    L += ["", "## Ручная оценка и LLM-as-a-Judge", ""]
    if jm:
        L.append(f"Сравнено пар «ответ × критерий»: {jm['pairs'] * 4} ({jm['pairs']} ответов). "
                 f"Точное совпадение оценок: {jm['exact'] * 100:.0f}%, средняя абсолютная разница: {jm['mae']:.2f}, "
                 f"смещение judge (judge − человек): {jm['bias']:+.2f}.")
        for t, v in jm["judge_mean"].items():
            L.append(f"- Модель {t}: средняя оценка judge {v:.2f} / 8")
    else:
        L.append("Недостаточно данных: нужны заполненные `manual_scoring.csv` и `judge_results.csv`.")
    open("summary.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump({"metrics": M, "manual": man, "judge_vs_manual": jm}, open("metrics.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2, default=str)
    print("\n".join(L))
    print("\nФайлы: summary.md, metrics.json")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("run", cmd_run), ("repeats", cmd_repeats)):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--tag", required=True, choices=["A", "B"])
        p.set_defaults(fn=fn)
    p = sub.add_parser("judge")
    p.add_argument("--model", required=True)
    p.set_defaults(fn=cmd_judge)
    p = sub.add_parser("manual")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_manual)
    p = sub.add_parser("summary")
    p.set_defaults(fn=cmd_summary)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
