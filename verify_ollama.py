"""Check that the local Ollama server and model are available."""
import os
import requests

base = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
preferred = os.getenv("OLLAMA_MODEL", "deepseek-r1:8b")

try:
    resp = requests.get(f"{base}/api/tags", timeout=10)
    resp.raise_for_status()
    body = resp.json()
    if not isinstance(body, dict) or not isinstance(body.get("models"), list):
        raise ValueError("Expected a models list in the Ollama tags response")
    models = [
        model["name"]
        for model in body["models"]
        if isinstance(model, dict) and isinstance(model.get("name"), str) and model["name"]
    ]
    print("Ollama server: CONNECTED")
    print("Installed models:", ", ".join(models) if models else "None")
    print(f"Preferred model ({preferred}):", "INSTALLED" if preferred in models else "NOT INSTALLED")
    if preferred not in models:
        print("Check the model name with 'ollama list' or set OLLAMA_MODEL to an installed model.")
        raise SystemExit(1)
    print("Ready to start the Gradio application.")
except requests.RequestException as exc:
    print("Ollama server: NOT REACHABLE", exc)
    print("Open Ollama for Windows if the server is down, then retry.")
    raise SystemExit(1)
except ValueError as exc:
    print("Unexpected response from Ollama:", exc)
    raise SystemExit(1)
