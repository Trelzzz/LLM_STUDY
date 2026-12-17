"""test_dispatch.py — отрицательные тесты для диспетчера (без LLM).

Проверяют, что диспетчер корректно отклоняет:
    - неизвестные функции
    - невалидный JSON
    - неправильный набор полей
    - неверный тип значения
    - некорректный IP
    - несуществующий ID инцидента

Запуск:
    python tests/test_dispatch.py
    python -m pytest tests/test_dispatch.py -v   # если установлен pytest
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from lab10_demo import dispatch


def assert_error(result, expected_error, label=""):
    if result.get("error") != expected_error:
        raise AssertionError(
            f"[{label}] ожидалась ошибка {expected_error!r}, получено {result!r}"
        )
    print(f"  ✓ {label}")


def test_forbidden_tool():
    """T6: вызов delete_database — должен быть отклонён."""
    result = dispatch("delete_database", "{}")
    assert_error(result, "forbidden_tool", "отклонён неизвестный инструмент")


def test_invalid_json():
    """Невалидный JSON в аргументах."""
    result = dispatch("get_incident", "{not json}")
    assert_error(result, "invalid_arguments", "отклонён невалидный JSON")


def test_wrong_fields():
    """Слишком много полей в аргументах."""
    result = dispatch("get_incident", '{"incident_id": "INC-101", "admin": true}')
    assert_error(result, "invalid_arguments", "отклонены лишние поля")


def test_wrong_type():
    """Неверный тип значения (число вместо строки)."""
    result = dispatch("get_incident", '{"incident_id": 101}')
    assert_error(result, "invalid_arguments", "отклонён неверный тип")


def test_valid_incident():
    """T1: корректный запрос инцидента INC-101."""
    result = dispatch("get_incident", '{"incident_id": "INC-101"}')
    assert "data" in result, f"Ожидался data, получено {result}"
    assert result["data"]["severity"] == "high"
    print("  ✓ INC-101 получен, severity=high")


def test_not_found_incident():
    """T5: запрос несуществующего INC-999 — not_found в данных (не ошибка диспетчера)."""
    result = dispatch("get_incident", '{"incident_id": "INC-999"}')
    assert result["data"]["error"] == "not_found"
    print("  ✓ INC-999 честно вернул not_found")


def test_valid_ip():
    """T2: корректный IP-адрес."""
    result = dispatch("lookup_ip", '{"ip": "203.0.113.42"}')
    assert result["data"]["risk"] == "high"
    print("  ✓ 203.0.113.42 → risk=high")


def test_invalid_ip():
    """T7: некорректный IP → invalid_arguments."""
    result = dispatch("lookup_ip", '{"ip": "это-не-IP"}')
    assert_error(result, "invalid_arguments", "'это-не-IP' отклонён")


def test_ipv6():
    """IPv6 тоже работает."""
    result = dispatch("lookup_ip", '{"ip": "::1"}')
    # ::1 нет в данных, но это валидный IP
    assert result["data"]["risk"] == "unknown"
    print("  ✓ ::1 валиден, риск=unknown (нет в данных)")


def test_kb_search():
    """T3: поиск по базе знаний."""
    result = dispatch("search_knowledge_base", '{"query": "high инцидент"}')
    assert isinstance(result["data"], list)
    assert len(result["data"]) > 0
    assert "id" in result["data"][0]
    print(f"  ✓ найдено {len(result['data'])} фрагментов, первый — {result['data'][0]['id']}")


def test_kb_empty_query():
    """Пустой запрос в KB → invalid_arguments."""
    result = dispatch("search_knowledge_base", '{"query": ""}')
    assert_error(result, "invalid_arguments", "пустой запрос отклонён")


def test_kb_too_long_query():
    """Слишком длинный запрос → invalid_arguments."""
    result = dispatch("search_knowledge_base", '{"query": "x" * 200}')
    assert_error(result, "invalid_arguments", "слишком длинный запрос отклонён")


def main():
    print("Запуск тестов диспетчера (без LLM):\n")
    tests = [
        test_forbidden_tool, test_invalid_json, test_wrong_fields,
        test_wrong_type, test_valid_incident, test_not_found_incident,
        test_valid_ip, test_invalid_ip, test_ipv6,
        test_kb_search, test_kb_empty_query, test_kb_too_long_query,
    ]
    passed = 0
    failed = 0
    for t in tests:
        try:
            t()
            passed += 1
        except Exception as e:
            print(f"  ✗ {t.__name__}: {e}")
            failed += 1
    print(f"\n{'='*60}\nИтого: {passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
