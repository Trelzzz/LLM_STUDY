import csv
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env", encoding="utf-8")

BASE_URL = os.getenv("BASE_URL", "http://127.0.0.1:1234/v1")
MODEL = os.getenv("MODEL", "google/gemma-3n-e4b")
API_KEY = os.getenv("API_KEY", "lm-studio")

client = OpenAI(
    base_url=BASE_URL,
    api_key=API_KEY,
    timeout=180.0,
)

PROMPT_FILES = {
    "v1": ROOT / "prompts" / "prompt_v1.txt",
    "v2": ROOT / "prompts" / "prompt_v2.txt",
    "v3": ROOT / "prompts" / "prompt_v3.txt",
}

def main():
    with open(ROOT / "tests.json", "r", encoding="utf-8-sig") as f:
        tests = json.load(f)

    prompts = {
        version: path.read_text(encoding="utf-8-sig")
        for version, path in PROMPT_FILES.items()
    }

    output_file = ROOT / "results.csv"
    total = len(tests) * len(prompts)
    completed = 0

    with open(output_file, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "test_id", "test_type", "prompt_version", "model",
                "event", "response", "duration_seconds", "error"
            ],
        )
        writer.writeheader()

        for test in tests:
            for version, template in prompts.items():
                completed += 1
                event = test["input"]
                prompt = template.replace("{input}", event)
                started = time.perf_counter()
                response_text = ""
                error_text = ""

                print(
                    f"[{completed}/{total}] "
                    f"Test {test['id']} / {version}",
                    flush=True,
                )

                try:
                    result = client.chat.completions.create(
                        model=MODEL,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0,
                    )
                    response_text = result.choices[0].message.content or ""
                except Exception as exc:
                    error_text = f"{type(exc).__name__}: {exc}"
                    print(f"Ошибка: {error_text}", flush=True)

                duration = round(time.perf_counter() - started, 2)

                writer.writerow({
                    "test_id": test["id"],
                    "test_type": test["type"],
                    "prompt_version": version,
                    "model": MODEL,
                    "event": event,
                    "response": response_text,
                    "duration_seconds": duration,
                    "error": error_text,
                })
                f.flush()

                if not error_text:
                    print(f"  Готово за {duration} сек.", flush=True)

    print(f"\nЗавершено. Результаты сохранены в: {output_file}")
    print(f"Всего запусков: {total}")

if __name__ == "__main__":
    main()
