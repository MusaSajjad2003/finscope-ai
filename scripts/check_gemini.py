"""Verify the Gemini API key and find a model that works for it."""
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finscope import config  # noqa: E402

BASE = "https://generativelanguage.googleapis.com/v1beta"
PREFERRED = [
    "gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.6-flash",
    "gemini-3.7-flash", "gemini-3.8-flash", "gemini-flash-latest",
    "gemini-3.1-flash-lite", "gemini-flash-lite-latest",
]


def main():
    if not config.GEMINI_API_KEY:
        sys.exit("GEMINI_API_KEY is empty. Add it to .env, save, and rerun.")
    headers = {"x-goog-api-key": config.GEMINI_API_KEY}

    r = requests.get(f"{BASE}/models", headers=headers, params={"pageSize": 200}, timeout=30)
    if r.status_code != 200:
        sys.exit(f"Could not list models: HTTP {r.status_code}\n{r.text[:400]}")
    available = {
        m["name"].split("/")[-1]
        for m in r.json().get("models", [])
        if "generateContent" in m.get("supportedGenerationMethods", [])
    }

    order = []
    for name in [config.GEMINI_MODEL] + PREFERRED:
        if name in available and name not in order:
            order.append(name)
    if not order:
        sys.exit("None of the preferred models are available. Send me the model list.")

    body = {"contents": [{"parts": [{"text": "Reply with exactly: FinScope Gemini OK"}]}]}
    for model in order:
        print(f"Trying {model} ...", end=" ", flush=True)
        r = requests.post(f"{BASE}/models/{model}:generateContent",
                          headers=headers, json=body, timeout=90)
        print(f"HTTP {r.status_code}")
        if r.status_code == 200:
            parts = r.json()["candidates"][0]["content"].get("parts", [])
            text = "".join(p.get("text", "") for p in parts).strip()
            print(f"Gemini replied: {text}")
            print(f"\nSUCCESS. Put this line in your .env file:\nGEMINI_MODEL={model}")
            return
        print("   ", r.text[:200].replace("\n", " "))

    sys.exit("No model worked. Send me the output above (never the key).")


if __name__ == "__main__":
    main()