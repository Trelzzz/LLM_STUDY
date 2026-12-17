from openai import OpenAI
import csv
import time

client = OpenAI(
    base_url="http://127.0.0.1:1234/v1",
    api_key="lm-studio",
    timeout=120,
    max_retries=2
)

model = "google/gemma-3n-e4b"

prompts = [
    "What is 2 + 2? Reply briefly.",
    "Translate to Russian: The weather is nice today.",
    "Write a Python function that adds two numbers.",
    "Name three planets in the Solar System.",
    "Summarize in one sentence: The meeting was postponed until Friday because the manager was ill.",
    "Explain what a variable is in programming in one sentence.",
    "Write a polite email asking to reschedule a meeting.",
    "Give two advantages of using renewable energy.",
    "Find the error in this code: print('Hello'",
    "Answer only with yes or no: Is water necessary for human life?"
]

with open("results.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow([
        "model", "prompt", "response",
        "score_accuracy", "score_relevance",
        "score_clarity", "score_instruction"
    ])

    for i, prompt in enumerate(prompts, 1):
        print(f"\n[{i}/10] {prompt}", flush=True)
        response = ""

        for attempt in range(1, 4):
            try:
                result = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_tokens=250
                )
                response = result.choices[0].message.content or ""
                break
            except Exception as e:
                print(f"Попытка {attempt}/3: {e}", flush=True)
                if attempt < 3:
                    time.sleep(3)
                else:
                    response = f"ERROR: {e}"

        print(response, flush=True)
        writer.writerow([model, prompt, response, "", "", "", ""])
        f.flush()
        time.sleep(2)

print("\nГотово. Файл: C:\\labass\\LM\\results.csv")
