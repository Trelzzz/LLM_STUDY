"""Собирает отчёт report/report.docx из results/metrics.json и results/per_query.csv.
Запуск: python report/build_report.py   (после python src/evaluate.py ...)"""
import csv, json, sys
from pathlib import Path
from collections import Counter
import numpy as np
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from common import load_jsonl, make_embedder, Index   # noqa: E402

M = json.load(open(ROOT / "results" / "metrics.json", encoding="utf-8"))
PQ = list(csv.DictReader(open(ROOT / "results" / "per_query.csv", encoding="utf-8")))
corpus = load_jsonl(ROOT / "data" / "corpus.jsonl")
queries = load_jsonl(ROOT / "data" / "queries.jsonl")
long_docs = load_jsonl(ROOT / "data" / "long_docs.jsonl")
long_q = load_jsonl(ROOT / "data" / "long_queries.jsonl")
methods = M["methods"]
dense = [m for m in methods if m != "tfidf"]
best = max(dense, key=lambda m: M["main"][m]["MRR"]) if dense else None
NAMES = {"tfidf": "Ключевой поиск (TF-IDF)", "lsa-word": "LSA по словам (офлайн)", "lsa-char": "LSA по символьным n-граммам (офлайн)"}
def nm(m): return NAMES.get(m, m)
f2 = lambda x: f"{x:.3f}"

# ------------------------------------------------------------ оформление
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin, sec.right_margin, sec.top_margin, sec.bottom_margin = Cm(3), Cm(1.5), Cm(2), Cm(2)

def set_font(style, size, bold=None, color=None):
    style.font.name = "Times New Roman"; style.font.size = Pt(size)
    rpr = style.element.get_or_add_rPr(); rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rpr.append(rf)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rf.get(qn(a)) is not None: del rf.attrib[qn(a)]
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), "Times New Roman")
    if bold is not None: style.font.bold = bold
    if color is not None: style.font.color.rgb = color

st = doc.styles
set_font(st["Normal"], 12)
st["Normal"].paragraph_format.space_after = Pt(6); st["Normal"].paragraph_format.line_spacing = 1.3
for name, size in (("Heading 1", 15), ("Heading 2", 13)):
    set_font(st[name], size, True, RGBColor(0, 0, 0))
    st[name].paragraph_format.space_before = Pt(14); st[name].paragraph_format.space_after = Pt(6)
    st[name].paragraph_format.keep_with_next = True
set_font(st["List Bullet"], 12)

def P(text="", bold=False, italic=False, align=None, size=None, after=None):
    p = doc.add_paragraph(); r = p.add_run(text); r.bold = bold; r.italic = italic
    if size: r.font.size = Pt(size)
    if align == "c": p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == "j": p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if after is not None: p.paragraph_format.space_after = Pt(after)
    return p
def B(text):
    p = doc.add_paragraph(style="List Bullet"); p.add_run(text); return p
def H1(t): doc.add_heading(t, 1)
def H2(t): doc.add_heading(t, 2)
def code(text):
    for line in text.split("\n"):
        p = doc.add_paragraph(); r = p.add_run(line); r.font.name = "Courier New"; r.font.size = Pt(10)
        r._element.rPr.rFonts.set(qn("w:eastAsia"), "Courier New")
        p.paragraph_format.space_after = Pt(0); p.paragraph_format.line_spacing = 1.0; p.paragraph_format.left_indent = Cm(0.5)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)

def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr(); s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), color); tcPr.append(s)

def table(header, rows, widths, caption=None, size=10, align_right_from=None):
    tot = sum(widths)
    if tot > 16.4: widths = [w * 16.4 / tot for w in widths]
    if caption:
        c = P(caption, italic=True, size=11, after=3); c.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1, cols=len(header)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.text = ""; r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(size)
        shade(c, "D9E2F3")
    trPr = t.rows[0]._tr.get_or_add_trPr(); th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); trPr.append(th)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""; para = cells[i].paragraphs[0]; r = para.add_run(str(v)); r.font.size = Pt(size)
            if align_right_from is not None and i >= align_right_from: para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for i, w in enumerate(widths):
        t.columns[i].width = Cm(w)
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Cm(w)
            for para in row.cells[i].paragraphs:
                para.paragraph_format.space_after = Pt(1); para.paragraph_format.line_spacing = 1.0
    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return t

# нумерация страниц
fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = fp.add_run()
for typ, txt in (("begin", None), (None, "PAGE"), ("end", None)):
    if typ:
        e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), typ)
    else:
        e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt
    run._r.append(e)

# ------------------------------------------------------------ титул
P("Министерство науки и высшего образования Российской Федерации", align="c", after=0)
P("ФГБОУ ВО «Сибирский государственный автомобильно-дорожный университет (СибАДИ)»", bold=True, align="c", after=0)
for _ in range(6): P("", after=12)
P("ОТЧЁТ", bold=True, align="c", size=20, after=4)
P("по лабораторной работе № 7", align="c", size=14, after=4)
P("ЭМБЕДДИНГЫ И СЕМАНТИЧЕСКИЙ ПОИСК", bold=True, align="c", size=16, after=4)
P("Предметная область (вариант 1): регламенты информационной безопасности", align="c", after=4)
for _ in range(7): P("", after=12)
P("Выполнил: студент группы ________  ____________________ (ФИО)", after=2)
P("Проверил: ____________________ (должность, ФИО)", after=2)
for _ in range(4): P("", after=12)
P("Омск • 2026", align="c")
doc.add_page_break()

# ------------------------------------------------------------ 1. цель
H1("1. Цель работы")
P("Освоить построение воспроизводимого контура семантического поиска: подготовка корпуса документов → получение эмбеддингов → "
  "вычисление меры близости → выдача top-k результатов → оценка качества и производительности. Результаты работы служат основой "
  "для последующей лабораторной работы по RAG.", align="j")
P("В работе реализованы: поиск по корпусу регламентов ИБ с косинусным сходством, базовая линия на основе ключевого поиска (TF-IDF), "
  "расчёт Precision@k, Recall@k, MRR и задержки, эксперимент с размером фрагментов (две схемы разбиения) и сравнение нескольких методов получения "
  "векторных представлений.", align="j")

# ------------------------------------------------------------ 2. среда
env = M["environment"]
H1("2. Оборудование, программная среда и модели эмбеддингов")
table(["Параметр", "Значение"], [
    ["Дата запуска", env["date"]], ["Платформа", env["platform"]],
    ["Процессор / число логических CPU", f"{env['processor']} / {env['cpu_count']}"],
    ["Устройство вычислений", env["device"]], ["Python", env["python"]],
    ["numpy / scikit-learn", f"{env['numpy']} / {env['scikit-learn']}"],
    ["sentence-transformers", env.get("sentence-transformers", "не установлен")],
    ["Нормализация векторов", "включена (L2), косинус = скалярное произведение"],
    ["Язык корпуса", "русский"],
    ["Число документов основного корпуса (N)", env["n_corpus"]],
], [6.5, 10.5], "Таблица 1 — Среда выполнения")
rows = []
for m in methods:
    r = M["main"][m]
    rows.append([nm(m), "ключевой" if m == "tfidf" else "векторный", r["dim"] if m != "tfidf" else f"{r['dim']} (разреженный)", f"{r['build_time_s']:.3f}"])
table(["Метод", "Тип", "Размерность", "Время построения индекса, с"], rows, [6.8, 2.7, 3.7, 3.8], "Таблица 2 — Методы и параметры индекса (основной корпус)", align_right_from=1)
if M["skipped"]:
    P("Методы, которые не удалось запустить в среде выполнения (запись в results/metrics.json, поле skipped):", bold=True)
    for k, v in M["skipped"].items(): B(f"{k} — {v}")
    P("Нейросетевые модели sentence-transformers в этом запуске не участвовали, поэтому в таблицах отсутствуют. В качестве векторных методов "
      "использованы офлайн-эмбеддинги на основе латентно-семантического анализа (LSA: TF-IDF → усечённое SVD). Это классический, но не нейросетевой "
      "подход; выводы о нейросетевых моделях по этим данным делать нельзя. Для запуска нейросетевых моделей см. README.", align="j")

# ------------------------------------------------------------ 3. корпус
H1("3. Корпус и способ разбиения документов")
H2("3.1. Основной корпус")
cats = Counter(c["category"] for c in corpus); acc = Counter(c["access"] for c in corpus)
P(f"Основной корпус состоит из {len(corpus)} коротких синтетических положений регламентов ИБ (по одному предложению, {min(len(c['text']) for c in corpus)}–{max(len(c['text']) for c in corpus)} символов), "
  f"сгруппированных в {len(cats)} категорий (учётные записи, пароли, резервное копирование, инциденты, журналирование и др.). Каждая запись содержит поля id, text, "
  "category, access (уровень доступа: общий / ИТ / ИБ) и source. Реальные персональные данные, пароли, ключи и закрытые сведения в корпусе отсутствуют. "
  "Короткие документы индексируются целиком, разбиение на фрагменты для них не применяется.", align="j")
P("Распределение по уровням доступа: " + ", ".join(f"{k} — {v}" for k, v in sorted(acc.items())) + ".")
H2("3.2. Корпус длинных документов и схемы разбиения")
P(f"Для эксперимента с размером фрагмента подготовлено {len(long_docs)} длинных регламента (по 1700–1900 символов, по 6 разделов в каждом): "
  + "; ".join(d["title"] for d in long_docs) + ". Разбиение выполняется жадно по границам предложений с перекрытием соседних фрагментов.", align="j")
sc = M["chunk_schemes"]
table(["Схема", "Целевой размер, симв.", "Перекрытие, симв.", "Число фрагментов", "Средний размер, симв."], [
    [s, sc[s]["size"], sc[s]["overlap"], M["chunking"][s][methods[0]]["n_items"], f"{M['chunking'][s][methods[0]]['mean_chunk_chars']:.0f}"] for s in ("A", "B")
], [2.2, 3.6, 3.4, 3.6, 3.8], "Таблица 3 — Схемы разбиения", align_right_from=1)

# ------------------------------------------------------------ 4. алгоритм
H1("4. Алгоритм построения индекса и поиска")
for t in ["Загрузка корпуса (data/corpus.jsonl) и подготовка списка текстов.",
          "Получение векторных представлений документов выбранным методом; векторы нормализуются (L2).",
          "Индекс хранит матрицу N × D, исходные тексты и метаданные (id, категория, уровень доступа).",
          "Запрос кодируется тем же методом; косинусное сходство считается как произведение матрицы документов на вектор запроса.",
          "Если задан фильтр доступа, оценки недопустимых документов обнуляются до ранжирования (−∞), затем выбираются top-k по убыванию сходства.",
          "Для базовой линии строится TF-IDF-матрица по словам (без стемминга), ранжирование также по косинусу."]:
    doc.add_paragraph(t, style="List Number")
code("emb = model.encode(texts, normalize_embeddings=True)   # N x D\nscores = emb @ q                                       # косинус при нормализации\ntop_k = np.argsort(scores)[::-1][:k]")

# ------------------------------------------------------------ 5. запросы
H1("5. Контрольные запросы и эталон релевантности")
P(f"Подготовлено {len(queries)} запросов; для каждого заранее вручную определено множество релевантных документов R (до просмотра результатов поиска). "
  "Запросы намеренно смешанные: часть содержит слова из документов (точное совпадение), часть сформулирована иначе (синонимы, разговорные слова, другая словоформа).", align="j")
table(["id", "Запрос", "Релевантные документы"], [[q["id"], q["query"], ", ".join(q["relevant"])] for q in queries], [1.5, 10.0, 5.5], "Таблица 4 — Контрольные запросы и эталон")
P(f"Для эксперимента с фрагментами заданы {len(long_q)} запросов; эталон — предложение с ответом в длинном документе. "
  "Фрагмент считается релевантным, если целиком содержит это предложение (из-за перекрытия таких фрагментов может быть два).", align="j")

# ------------------------------------------------------------ 6. метрики
H1("6. Результаты")
H2("6.1. Результаты по запросам")
def pq(method, exp="main"):
    return {r["query_id"]: r for r in PQ if r["experiment"] == exp and r["method"] == method}
shown = ["tfidf"] + ([best] if best else [])
rows = []
qt = {q["id"]: q["query"] for q in queries}
for i, q in enumerate(queries, 1):
    for m in shown:
        r = pq(m)[q["id"]]
        rows.append([i, qt[q["id"]], "ключевой" if m == "tfidf" else "эмбеддинги", r["top1"], r["top3"].replace(" ", ", "),
                     r["first_relevant_rank"] or "—", f"{float(r['latency_ms']):.2f}"])
table(["№", "Запрос", "Метод", "Top-1", "Top-3", "Первый релев. ранг", "Время, мс"], rows,
      [0.9, 5.4, 2.1, 1.4, 3.1, 2.3, 1.8], f"Таблица 5 — Результаты по запросам (ключевой поиск и «{nm(best)}»); «—» = релевантный документ вне top-10", size=9, align_right_from=3)
P("Полные результаты (top-10 всех методов по всем запросам) сохранены в results/search_results.csv и results/per_query.csv.")

H2("6.2. Сводные метрики основного эксперимента")
ceil3 = np.mean([min(len(q["relevant"]), 3) / 3 for q in queries])
ceilR = np.mean([min(len(q["relevant"]), 3) / len(q["relevant"]) for q in queries])
rows = [[nm(m), f2(M["main"][m]["P@1"]), f2(M["main"][m]["P@3"]), f2(M["main"][m]["R@3"]), f2(M["main"][m]["P@5"]), f2(M["main"][m]["R@5"]),
         f2(M["main"][m]["MRR"]), f"{M['main'][m]['latency_ms']:.2f}"] for m in methods]
rows.append(["Теоретический максимум", "1.000", f2(ceil3), f2(ceilR), "—", "—", "1.000", "—"])
table(["Метод", "P@1", "P@3", "R@3", "P@5", "R@5", "MRR", "Ср. задержка, мс"], rows, [5.2, 1.3, 1.3, 1.3, 1.3, 1.3, 1.4, 2.4], "Таблица 6 — Метрики основного корпуса (N = %d, запросов: %d)" % (len(corpus), len(queries)), size=9, align_right_from=1)
P(f"Примечание. У большинства запросов один релевантный документ, поэтому P@3 не может превышать 1/3: верхняя граница усреднённого P@3 для этого набора равна {ceil3:.3f}. "
  "Задержка — среднее время одного запроса (кодирование запроса, сходство со всеми документами, сортировка), 30 повторов после прогрева.", italic=True, size=11, align="j")

H2("6.3. Эксперимент с размером фрагмента")
rows = []
for s in ("A", "B"):
    for m in methods:
        r = M["chunking"][s][m]
        rows.append([f"{s} ({sc[s]['size']}/{sc[s]['overlap']})", nm(m), r["n_items"], f2(r["P@1"]), f2(r["P@3"]), f2(r["R@3"]), f2(r["MRR"]), f"{r['latency_ms']:.2f}"])
table(["Схема (разм./перекр.)", "Метод", "Число фрагм.", "P@1", "P@3", "R@3", "MRR", "Задерж., мс"], rows,
      [2.8, 4.6, 1.8, 1.3, 1.3, 1.3, 1.3, 2.0], "Таблица 7 — Влияние схемы разбиения (%d запросов к длинным документам)" % len(long_q), size=9, align_right_from=2)
sents = []
step = 1 / len(long_q)
for m in methods:
    a, b = M["chunking"]["A"][m], M["chunking"]["B"][m]
    d_mrr = abs(a["MRR"] - b["MRR"])
    verdict = "MRR практически не различается" if d_mrr < 0.03 else f"по MRR лучше схема {'A' if a['MRR'] > b['MRR'] else 'B'}"
    sents.append(f"«{nm(m)}»: {verdict} (A — {f2(a['MRR'])}, B — {f2(b['MRR'])}); P@1: A — {f2(a['P@1'])}, B — {f2(b['P@1'])}.")
P("Сравнение схем: " + " ".join(sents), align="j")
P(f"Следует учитывать масштаб: запросов {len(long_q)}, поэтому один запрос меняет P@1 на {step:.3f}. Различия в 1–2 запроса не позволяют делать твёрдых выводов о превосходстве схемы.", align="j")
P(f"Возможное объяснение наблюдаемых различий (гипотеза, в этом эксперименте не проверялась отдельно). Крупный фрагмент (схема B, в среднем {M['chunking']['B'][methods[0]]['mean_chunk_chars']:.0f} символов) включает 2–3 темы, поэтому его вектор «усредняет» их, "
  "и нужное предложение оказывается окружено посторонним текстом. Мелкий фрагмент (схема A) точнее локализует ответ, но может "
  "отрывать предложение от контекста. Сравнивать Recall@3 между схемами нужно осторожно: в схеме B всего %d фрагментов, и top-3 охватывает %.0f %% индекса, "
  "а в схеме A (%d фрагментов) — %.0f %%, поэтому более высокий R@3 у крупных фрагментов частично объясняется малым размером индекса." % (
      M["chunking"]["B"][methods[0]]["n_items"], 300 / M["chunking"]["B"][methods[0]]["n_items"],
      M["chunking"]["A"][methods[0]]["n_items"], 300 / M["chunking"]["A"][methods[0]]["n_items"]), align="j")

# ------------------------------------------------------------ 7. сравнение
H1("7. Сравнение с ключевым поиском")
if best:
    tf, bs = pq("tfidf"), pq(best)
    def rk(r): return int(r["first_relevant_rank"]) if r["first_relevant_rank"] else 99
    win = [q["id"] for q in queries if rk(bs[q["id"]]) < rk(tf[q["id"]])]
    lose = [q["id"] for q in queries if rk(bs[q["id"]]) > rk(tf[q["id"]])]
    tie = len(queries) - len(win) - len(lose)
    both_miss = [q["id"] for q in queries if rk(bs[q["id"]]) == 99 and rk(tf[q["id"]]) == 99]
    show = lambda ids: ", ".join(f"{i} («{qt[i]}»)" for i in ids) if ids else "таких запросов нет"
    P(f"Лучший векторный метод по MRR — «{nm(best)}» (MRR {f2(M['main'][best]['MRR'])} против {f2(M['main']['tfidf']['MRR'])} у ключевого поиска; "
      f"R@3 {f2(M['main'][best]['R@3'])} против {f2(M['main']['tfidf']['R@3'])}). По запросам: векторный метод нашёл релевантный документ выше — {len(win)}, "
      f"ключевой — {len(lose)}, одинаково — {tie}.", align="j")
    P("Выиграл векторный метод: " + show(win) + ".", align="j")
    P("Выиграл ключевой поиск: " + show(lose) + ".", align="j")
    P("Не нашли ни ключевой, ни векторный метод (вне top-10): " + show(both_miss) + ".", align="j")
P("Анализ причин. Ключевой поиск без нормализации слов не сопоставляет разные формы одного слова («увольнение» — «уволенного», «серверная» — «серверное»), "
  "поэтому проигрывает на запросах с иной словоформой. Преимущество метода на символьных n-граммах в этом эксперименте объясняется прежде всего "
  "морфологией (общие подстроки), а не «пониманием смысла»: запросы, где нет общих корней со словами документа («бэкап» вместо «резервная копия», «из дома» вместо "
  "«удалённое подключение»), решаются плохо или не решаются ни одним из методов. Для таких запросов нужны модели, обученные на больших корпусах и знающие синонимы. "
  "Запрос с точным идентификатором («правило 3-2-1», q12) нашли оба метода. Для моделей без лексического сигнала такие запросы рискованнее, поэтому на практике часто применяют гибридный поиск (ключевой + векторный); в этой работе он не проверялся.", align="j")

# ------------------------------------------------------------ 8. ИБ
H1("8. Анализ информационной безопасности")
H2("8.1. Риски данных и векторов")
for t in ["Эмбеддинги не являются шифрованием или анонимизацией: по вектору и модели можно оценить тему и содержание исходного фрагмента, а модели инверсии способны частично восстанавливать текст. Векторы нужно защищать так же, как исходные документы.",
          "Корпус синтетический: реальные пароли, токены, персональные данные и сведения ограниченного доступа в репозиторий не включались; секреты в файлы и Git не помещаются (см. .gitignore).",
          "Модели запускаются локально; тексты во внешний API не передаются. При использовании внешнего API нужно письменно зафиксировать, куда уходят тексты и что хранит поставщик.",
          "Сериализованный индекс (pickle) небезопасно загружать из недоверенного источника: файл может исполнить произвольный код. Индексы пересоздаются из исходных данных."]:
    B(t)
H2("8.2. Где применять фильтрацию прав доступа")
P("Ситуация: индекс содержит внутренние документы нескольких подразделений, пользователь должен видеть только документы своего подразделения. "
  "Фильтрацию следует применять на обоих этапах, с приоритетом первого:", align="j")
B("До поиска (pre-filter). Права проверяются по метаданным записи, и недопустимые записи не участвуют в ранжировании. Это основной механизм: запрещённый фрагмент не попадает ни в top-k, ни в контекст, передаваемый генеративной модели, и не влияет на оценки и порядок выдачи.")
B("После поиска (post-filter). Повторная проверка прав на уровне источника перед выдачей защищает от ошибок индексации и устаревших метаданных (права могли измениться после построения индекса). Один post-filter недостаточен: при фильтрации после top-k пользователь может получить пустую или неполную выдачу, а число и порядок результатов раскрывают сведения о закрытых документах.")
P("Риски утечки: через текст ответа (фрагмент закрытого документа, вставленный в ответ или контекст модели); через метаданные (названия документов, авторы, категории, пути к файлам); "
  "через оценки сходства и число найденных результатов (по ним можно узнать, что закрытый документ на заданную тему существует); через сообщения об ошибках и логи запросов. "
  "Поэтому метаданные и оценки показываются только по разрешённым документам, а журналы поиска хранятся с ограниченным доступом.", align="j")
if best:
    try:
        idx = Index(make_embedder(best), corpus)
        qq = "что делать, если украли пароль"
        full = [(corpus[i]["id"], corpus[i]["access"]) for i, _ in idx.search(qq, 3)]
        filt = [(corpus[i]["id"], corpus[i]["access"]) for i, _ in idx.search(qq, 3, {"общий", "ИТ"})]
        P(f"Демонстрация (метод «{nm(best)}», запрос «{qq}»). Без фильтра top-3: " + ", ".join(f"{a} ({b})" for a, b in full) +
          ". Пользователь с правами «общий» и «ИТ»: " + ", ".join(f"{a} ({b})" for a, b in filt) +
          ". Документ уровня «ИБ» отсекается до ранжирования (src/search.py --access общий ИТ).", align="j")
    except Exception as e:
        print("демонстрация фильтра пропущена:", e)

# ------------------------------------------------------------ 9. выводы
H1("9. Выводы и ограничения эксперимента")
if best:
    B(f"Реализован воспроизводимый контур: корпус → векторизация → косинусное сходство → top-k → метрики. Лучший векторный метод ({nm(best)}) показал MRR {f2(M['main'][best]['MRR'])} и R@3 {f2(M['main'][best]['R@3'])} против {f2(M['main']['tfidf']['MRR'])} и {f2(M['main']['tfidf']['R@3'])} у ключевого поиска.")
if best:
    B(f"По запросам: векторный метод нашёл релевантный документ выше ключевого в {len(win)} случаях из {len(queries)}, ниже — в {len(lose)}, одинаково — в {tie}. Преимущество связано в основном с иной формой слов; полностью синонимичные запросы решаются плохо (см. раздел 7). Для практических систем разумно проверить гибридный поиск.")
B("Размер фрагмента влияет на результаты (в данном эксперименте различия между схемами невелики и сопоставимы с шагом в 1–2 запроса); схему разбиения нужно подбирать на собственных запросах (см. раздел 6.3).")
if best:
    SR = [r for r in csv.DictReader(open(ROOT / "results" / "search_results.csv", encoding="utf-8")) if r["experiment"] == "main" and r["method"] == best and r["rank"] == "1" and r["relevant"] == "0"]
    if SR:
        w = max(SR, key=lambda r: float(r["score"]))
        B(f"Высокая оценка сходства не гарантирует правильности: для запроса «{w['query']}» метод «{nm(best)}» поставил на первое место нерелевантный документ {w['doc_id']} с оценкой {float(w['score']):.3f}. Порог релевантности нужно подбирать для конкретной модели на собственных данных.")
H2("Ограничения")
for t in [f"Малый масштаб: {len(corpus)} документов и {len(queries)} запросов — один запрос заметно меняет усреднённые метрики; различия в несколько сотых нельзя считать значимыми.",
          "Корпус, запросы и эталон составлены одним автором, часть запросов намеренно сложная; абсолютные значения метрик не переносятся на реальные данные.",
          "Задержка измерена на одном компьютере на корпусе из десятков записей; на таком масштабе разница между методами и индексами малозаметна и не говорит о поведении при миллионах векторов.",
          "Для эксперимента с фрагментами использованы 4 документа и 14 запросов, схемы сравнивались при разном числе фрагментов (см. замечание про R@3)."]:
    B(t)
if M["skipped"]:
    B("Нейросетевые модели эмбеддингов (sentence-transformers) в этом запуске не выполнялись из-за отсутствия доступа к загрузке моделей; векторные методы в таблицах — офлайн-аналоги (LSA).")

out = ROOT / "report" / "report.docx"
doc.save(out); print("OK", out)
