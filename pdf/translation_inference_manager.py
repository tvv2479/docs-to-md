from __future__ import annotations

import os
import subprocess
import time
from typing import Any
from urllib.parse import urljoin

import requests

from pdf.config import get_configured_path

TRANSLATION_HOST = os.getenv("TRANSLATION_HOST", "127.0.0.1")
TRANSLATION_PORT = int(os.getenv("TRANSLATION_PORT", "8081"))
TRANSLATION_URL = f"http://{TRANSLATION_HOST}:{TRANSLATION_PORT}"

_server_process: subprocess.Popen[Any] | None = None


def start_translation_server() -> str:
    global _server_process

    if is_translation_server_ready():
        return TRANSLATION_URL

    llama_server = get_configured_path("PATH_TO_LLM_CPP_BINARY")
    translation_model = get_configured_path("TRANSLATION_MODEL_PATH")

    if not llama_server.is_file():
        raise FileNotFoundError(f"llama-server.exe не найден: {llama_server}")

    if not translation_model.is_file():
        raise FileNotFoundError(f"GGUF-модель не найдена: {translation_model}")

    _server_process = subprocess.Popen(
        [
            str(llama_server),
            "-m",
            str(translation_model),
            "--host",
            TRANSLATION_HOST,
            "--port",
            str(TRANSLATION_PORT),
            "-c",
            "4096",
            "-ngl",
            "10",
        ],
        creationflags=subprocess.CREATE_NEW_CONSOLE,
    )

    for _ in range(120):
        if is_translation_server_ready():
            return TRANSLATION_URL
        if _server_process.poll() is not None:
            raise RuntimeError(
                f"llama-server завершился с кодом {_server_process.returncode}"
            )
        time.sleep(1)

    stop_translation_server()
    raise TimeoutError("Сервер перевода не запустился за 120 секунд")


def stop_translation_server() -> None:
    global _server_process

    if _server_process is not None:
        if _server_process.poll() is None:
            _server_process.terminate()
            try:
                _server_process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                _server_process.kill()
                _server_process.wait(timeout=10)
        _server_process = None


def is_translation_server_ready() -> bool:
    try:
        response = requests.get(
            f"{TRANSLATION_URL}/health",
            timeout=2,
        )
        return response.status_code == 200
    except requests.RequestException:
        return False


def get_translation_model_id() -> str:
    response = requests.get(
        f"{TRANSLATION_URL}/v1/models",
        timeout=10,
    )
    response.raise_for_status()

    models = response.json().get("data", [])
    if not models:
        raise RuntimeError("Сервер перевода не сообщил ни одной модели")

    return models[0]["id"]


def translate_text(text: str) -> str:
    model_id = get_translation_model_id()

    response = requests.post(
        f"{TRANSLATION_URL}/v1/chat/completions",
        json={
            "model": model_id,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Переведи английский научный текст на русский язык. "
                        "Сохрани смысл, числа, единицы измерения, формулы, "
                        "ссылки и Markdown-разметку. "
                        "Не сокращай текст и не добавляй пояснений. "
                        "Верни только перевод."
                    ),
                },
                {
                    "role": "user",
                    "content": text,
                },
            ],
            "temperature": 0.1,
            "max_tokens": 4096,
        },
        timeout=600,
    )
    response.raise_for_status()

    return response.json()["choices"][0]["message"]["content"].strip()