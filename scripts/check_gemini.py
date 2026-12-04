"""Verify the Gemini API key and pick a working model."""
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finscope import config  # noqa: E402

BASE = "https://generativelanguage.googleapis.com/v1beta"
AVOID = ("lite", "preview", "exp", "image", "tts", "live", "audio", "latest", "thinking")


def main():
    if not config.GEMINI_API_KEY:
        sys.exit("GEMINI_API_KEY is empty. Add it to .env, save, and rerun.")
    headers = {"x-goog-api-key": config.GEMINI_API_KEY}

    r = requests.get(f"{BASE}/models", headers=headers, params={"pageSize": 100}, timeout=30)
    if r.status_code != 200:
        sys.exit(f"Could not list models: HTTP {r.status_code}\n{r.text[:400]}")

    models = [
        m["name"].split("/")[-1]
        for m in r.json().get("models", [])
        if "generateContent" in m.get("supportedGenerationMethods", [])
    ]
    flash = [m for m in models if "flash" in m]
    stable = [m for m in flash if not any(x in m for x in AVOID)]
    print("Flash models available to your key:")
    for m in flash:
        print("  -", m)

    if config.GEMINI_MODEL in models:
        model = config.GEMINI_MODEL
    elif stable:
        model = stable[0]
    elif flash:
        model = flash[0]
    elif models:
        model = models[0]
    else:
        sys.exit("No models support generateContent for this key.")
    print(f"\nUsing model: {model}")

    body = {"contents": [{"parts": [{"text": "Reply with exactly: FinScope Gemini OK"}]}]}
    r = requests.post(f"{BASE}/models/{model}:generateContent",
                      headers=headers, json=body, timeout=60)
    if r.status_code != 200:
        sys.exit(f"Generation failed: HTTP {r.status_code}\n{r.text[:400]}")
    text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
    print("Gemini replied:", text.strip())
    if model != config.GEMINI_MODEL:
        print(f"\nAdd this line to .env so we use the same model everywhere:\nGEMINI_MODEL={model}")


if __name__ == "__main__":
    main()