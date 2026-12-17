from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:1234/v1",
    api_key="lm-studio",
    timeout=120,
    max_retries=0
)

print("Sending request...")
r = client.chat.completions.create(
    model="google/gemma-3n-e4b",
    messages=[{"role": "user", "content": "What is 2 + 2? Reply with one number."}],
    max_tokens=10,
    temperature=0
)
print("ANSWER:", r.choices[0].message.content)
