import os
import json
import time
import csv
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# --- Клиенты ---
local_client = OpenAI(
    base_url="http://localhost:1234/v1",
    api_key="lm-studio"
)

cloud_client = OpenAI(
    base_url="https://oai.aihorde.net/v1",
    api_key="0000000000"  # анонимный ключ, регистрация не нужна
)


LOCAL_MODEL = "phi-4-mini-instruct"
CLOUD_MODEL = "koboldcpp/Llama-3.2-3B-Instruct"  # замените на модель из вашего списка

SYSTEM_PROMPT = "Отвечай точно и структурированно."

def ask(client, model, prompt):
    t0 = time.perf_counter()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2
    )
    elapsed = time.perf_counter() - t0
    text = response.choices[0].message.content
    usage = getattr(response, "usage", None)
    return {
        "text": text,
        "latency_s": round(elapsed, 3),
        "input_tok": getattr(usage, "prompt_tokens", None) if usage else None,
        "output_tok": getattr(usage, "completion_tokens", None) if usage else None,
    }

def main():
    with open("test.json", "r", encoding="utf-8") as f:
        cases = json.load(f)

    rows = []
    for case in cases:
        for label, client, model in [
            ("local", local_client, LOCAL_MODEL),
            ("cloud", cloud_client, CLOUD_MODEL),
        ]:
            print(f"[{case['id']}] {label}...", end=" ", flush=True)
            try:
                res = ask(client, model, case["prompt"])
                print(f"{res['latency_s']}s")
                rows.append({
                    "test_id": case["id"],
                    "type": case["type"],
                    "model": label,
                    "latency_s": res["latency_s"],
                    "input_tok": res["input_tok"],
                    "output_tok": res["output_tok"],
                    "answer": res["text"],
                    "error": ""
                })
            except Exception as e:
                print(f"ERROR: {e}")
                rows.append({
                    "test_id": case["id"],
                    "type": case["type"],
                    "model": label,
                    "latency_s": None,
                    "input_tok": None,
                    "output_tok": None,
                    "answer": "",
                    "error": str(e)
                })

    os.makedirs("results", exist_ok=True)
    with open("results/raw_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nГотово. Сохранено {len(rows)} строк в results/raw_results.csv")

if __name__ == "__main__":
    main()