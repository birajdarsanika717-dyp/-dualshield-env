import os
import requests

API_BASE_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o-mini")
HF_TOKEN = os.getenv("HF_TOKEN", "")
ENV_URL = os.getenv("ENV_URL", "http://localhost:7860")

from openai import OpenAI
client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)

def get_ai_answer(scenario, options):
    prompt = f"""
You are a women safety expert AI.
Situation: {scenario}
Options: {options}
Choose ONLY one option from the list. Reply with just the option name.
"""
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=50
    )
    return response.choices[0].message.content.strip()

def run_inference():
    print("DualShield Inference Starting...")
    print("="*50)

    obs = requests.post(f"{ENV_URL}/reset").json()
    total_score = 0.0
    steps = 0

    while not obs["done"]:
        print(f"\nTask {obs['task_id']}: {obs['scenario']}")
        print(f"Options: {obs['options']}")

        answer = get_ai_answer(obs["scenario"], obs["options"])
        print(f"AI Answer: {answer}")

        action = {
            "task_id": obs["task_id"],
            "answer": answer,
            "confidence": 0.9
        }
        obs = requests.post(f"{ENV_URL}/step", json=action).json()
        total_score += obs["reward"]
        steps += 1
        print(f"Score: {obs['reward']}")

    print("\n" + "="*50)
    print(f"Total Score: {total_score}")
    print(f"Average Score: {total_score/steps:.2f}")
    print(f"Steps: {steps}")

if __name__ == "__main__":
    run_inference()