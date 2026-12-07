"""AIS477 Lab 5: a local Python coding assistant using Ollama, FastAPI and Gradio."""

import os
import re

import gradio as gr
import requests
from fastapi import FastAPI

# Ollama runs on the student's own machine. No cloud API key is required.
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
PREFERRED_MODEL = os.getenv("OLLAMA_MODEL", "deepseek-r1:8b")

SYSTEM_PROMPT = """You are a specialized Python Coding Assistant.
Produce clear, correct, self-contained Python code for the user's request.
When asked for a function, include a meaningful function name, type hints,
a short docstring, important edge cases, and example usage.
Return ONLY Python code, without Markdown code fences or unrelated prose.
Do not claim that the generated code was executed or tested.
"""


def list_local_models() -> list[str]:
    """Discover models already installed in the local Ollama instance."""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        response.raise_for_status()
        return model_names(response.json())
    except (requests.RequestException, ValueError):
        return []


def model_names(body: object) -> list[str]:
    """Read model names from an Ollama tags response."""
    if not isinstance(body, dict) or not isinstance(body.get("models"), list):
        raise ValueError("Expected a models list in the Ollama tags response")
    return sorted({
        model["name"]
        for model in body["models"]
        if isinstance(model, dict) and isinstance(model.get("name"), str) and model["name"]
    })


def default_model(models: list[str]) -> str:
    """Prefer the dedicated coding model; otherwise use another installed model."""
    if PREFERRED_MODEL in models:
        return PREFERRED_MODEL
    for model in models:
        if "coder" in model.lower():
            return model
    return models[0] if models else PREFERRED_MODEL


def clean_code(text: str) -> str:
    """Extract a single Python code block when the model wraps its answer."""
    text = text.strip()
    # Some reasoning models emit a <think> block before their final response.
    # Do not show internal reasoning as generated Python code.
    text = re.sub(r"\A(?:<think>.*?</think>\s*)+", "", text, flags=re.DOTALL | re.IGNORECASE)
    if text.lower().startswith("<think>"):
        return ""
    blocks = re.findall(
        r"^```([^\r\n]*)\r?\n(.*?)^```[ \t]*\r?$",
        text,
        re.MULTILINE | re.DOTALL,
    )
    if len(blocks) == 1 and blocks[0][0].strip().lower() in {"", "python", "py"}:
        return blocks[0][1].strip()
    return text


def generate_python(prompt: str, model_name: str) -> tuple[str, str]:
    """Ask Ollama for Python code and return (code, status). Never executes it."""
    if not prompt or not prompt.strip():
        return "", "Please enter a request before clicking Generate."
    if not model_name:
        return "", "Select a local Ollama model."

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt.strip()},
        ],
        "stream": False,
        # DeepSeek can spend more than 1,024 tokens reasoning before producing code.
        "options": {"temperature": 0.2, "num_predict": 3072},
    }
    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat", json=payload, timeout=(5, 300)
        )
        response.raise_for_status()
        body = response.json()
        message = body.get("message") if isinstance(body, dict) else None
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            return "", "Unexpected response from Ollama: expected text in message.content."
        code = clean_code(message["content"])
        if body.get("done_reason") == "length":
            if not code:
                return "", "Ollama reached the output limit before returning code. Try a simpler prompt."
            return code, "Ollama reached the output limit. The generated code may be incomplete."
        if not code:
            return "", "Ollama returned no code. Try another prompt or model."

        # Ollama reports durations in nanoseconds, and token counts as integers.
        elapsed = body.get("total_duration", 0) / 1_000_000_000
        tokens = body.get("eval_count", 0)
        return code, f"Model: {model_name} | Output tokens: {tokens} | Ollama time: {elapsed:.1f}s"
    except requests.Timeout:
        return "", "Ollama took too long. Try a shorter prompt or a smaller model."
    except requests.ConnectionError:
        return "", "Cannot connect to Ollama. Open Ollama or run 'ollama serve', then retry."
    except requests.HTTPError as exc:
        details = exc.response.text[:350] if exc.response is not None else str(exc)
        return "", f"Ollama request failed: {details}. Check 'ollama list' and your model selection."
    except (ValueError, TypeError) as exc:
        return "", f"Unexpected response from Ollama: {exc}"
    except requests.RequestException as exc:
        return "", f"Ollama request failed: {exc}"


def refresh_models():
    """Refresh the dropdown after installing or starting a local model."""
    models = list_local_models()
    if not models:
        return gr.update(choices=[PREFERRED_MODEL], value=PREFERRED_MODEL)
    return gr.update(choices=models, value=default_model(models))


installed = list_local_models()
selected = default_model(installed)

with gr.Blocks(title="AIS477 | Local Python Coding Assistant") as gui:
    gr.Markdown("# 🐍 Local Python Coding Assistant")
    gr.Markdown(
        "**AIS477 — MLOps Lab 5**  |  Specialized coding assistant running "
        "entirely on your computer with **Ollama + Gradio + FastAPI**."
    )
    with gr.Row():
        model = gr.Dropdown(
            choices=installed or [PREFERRED_MODEL],
            value=selected,
            label="Locally installed Ollama model",
            interactive=True,
            scale=5,
        )
        refresh = gr.Button("↻ Refresh models", scale=1)
    prompt = gr.Textbox(
        label="Describe the Python function you want",
        placeholder="Write a Python function called is_prime(n) that returns True for prime numbers...",
        value=(
            "Write a Python function named is_prime(n) that returns True if "
            "n is prime and False otherwise. Handle n < 2 and include example calls."
        ),
        lines=4,
    )
    generate = gr.Button("Generate Python Function", variant="primary")
    output = gr.Code(label="Generated Python function", language="python", lines=22)
    status = gr.Textbox(label="Inference details / status", interactive=False, lines=2)
    gr.Markdown(
        "**How it works:** Gradio → Python/FastAPI → local Ollama `/api/chat` "
        "→ generated Python code. The application displays generated code; "
        "it does not execute it."
    )
    generate.click(fn=generate_python, inputs=[prompt, model], outputs=[output, status])
    refresh.click(fn=refresh_models, outputs=model)

app = FastAPI(title="AIS477 Local Python Coding Assistant")
app = gr.mount_gradio_app(app, gui, path="/")

# Run from the PROJECT ROOT using: python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
