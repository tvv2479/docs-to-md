from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from pdf.config import PROJECT_ROOT, get_configured_path

os.environ["TORCH_DEVICE"] = "cpu"
os.environ["SURYA_INFERENCE_BACKEND"] = "llamacpp"
os.environ["LLAMA_CPP_BINARY"] = str(
    get_configured_path("PATH_TO_LLM_CPP_BINARY")
)
os.environ["LLAMA_CPP_NGL"] = "10" # Первоначально была 4 и GPU импользоался максимум на 25%
os.environ["SURYA_INFERENCE_PARALLEL"] = "1"
os.environ["SURYA_INFERENCE_CTX_SIZE"] = "16384"


llama_port = int(os.getenv("SURYA_LLAMA_PORT", "8080"))
llama_host = os.getenv("SURYA_LLAMA_HOST", "127.0.0.1")
llama_url = f"http://{llama_host}:{llama_port}"


current_date = datetime.now().date()
log_dir = PROJECT_ROOT / "logs"
log_dir.mkdir(parents=True, exist_ok=True)
log_file = log_dir / f"inference_manager_{current_date:%d_%m_%Y}.log"

logging.basicConfig(
    level=logging.INFO,
    filename=log_file,
    filemode="a",
    format="%(name)s %(asctime)s %(levelname)s %(message)s",
    encoding="utf-8",
)

if os.getenv("HF_TOKEN"):
    logging.info("Токен Hugging Face загружен.")
else:
    logging.warning("HF_TOKEN не найден.")

# Импортировать после настройки переменных окружения.
from marker.models import create_model_dict
from surya.settings import settings


_ARTIFACT_DICT = None
_STARTED_BY_THIS_MODULE = False


def _get_artifact_dict() -> dict[str, Any]:
    """Create and cache Marker artifacts once for the lifetime of the process."""
    global _ARTIFACT_DICT

    if _ARTIFACT_DICT is None:
        _ARTIFACT_DICT = create_model_dict(inference_backend="llamacpp")

    return _ARTIFACT_DICT


def _get_inference_manager():
    """Return the cached inference manager."""
    return _get_artifact_dict()["inference_manager"]


def starter_inference_manager(
    action: str = "start", 
    report: bool = False
) -> dict[str, Any] | None:
    """
    Запустить или остановить сервер llama.cpp. \n

    action="start" — запустить, если сервер ещё не работает. \n
    action="stop"  — остановить, если сервер работает. \n
    По умолчанию при старте вернуть словарь артефактов Marker. \n
    report=True    — вернуть конфигурацию вместо словаря артефактов.
    """
    global _STARTED_BY_THIS_MODULE

    action = action.lower()
    if action not in {"start", "stop"}:
        logging.error("Неверное значение параметра 'action'. Должно быть 'start' или 'stop'.")
        raise ValueError("action должен быть 'start' или 'stop'")

    # Не создаём модели и менеджер при остановке, если их ещё не было.
    if action == "stop" and _ARTIFACT_DICT is None:
        logging.info("Менеджер не создавался; останавливать нечего.")
        return None

    try:
        manager = _get_inference_manager()

        if action == "start":
            if manager.backend.handle is None:
                manager.start()
                _STARTED_BY_THIS_MODULE = True
                logging.info("Сервер Surya/llama.cpp запущен.")
            else:
                logging.info("Сервер Surya/llama.cpp уже работает.")

            if report:
                return {
                    "Model_name": "=== SURYA CONFIGURATION ===",
                    "Backend": manager.method,
                    "Device": settings.TORCH_DEVICE_MODEL,
                    "llama binary": settings.LLAMA_CPP_BINARY,
                    "llama host": llama_host,
                    "llama port": llama_port,
                    "llama URL": llama_url,
                    "GPU layers": settings.LLAMA_CPP_NGL,
                    "Parallel": settings.SURYA_INFERENCE_PARALLEL,
                    "Context": settings.SURYA_INFERENCE_CTX_SIZE,
                }

            return _get_artifact_dict()

        # action == "stop"
        if manager.backend.handle is not None:
            manager.stop()
            logging.info("Сервер Surya/llama.cpp остановлен.")
        else:
            logging.info("Сервер Surya/llama.cpp уже остановлен.")

        _STARTED_BY_THIS_MODULE = False
        return None

    except Exception:
        logging.exception("Ошибка при управлении сервером Surya/llama.cpp.")
        raise


@contextmanager
def inference_server(report=False):
    """
    Контекст для работы с Marker/Surya. \n
    Если сервер запущен этим модулем, он будет остановлен и при исключении. \n
    По умолчанию yield'ит словарь артефактов Marker. \n
    report=True    — yield'ит конфигурацию вместо словаря артефактов.
    """
    artifact_dict = starter_inference_manager("start", report)
    should_stop = _STARTED_BY_THIS_MODULE

    try:
        yield artifact_dict
    finally:
        if should_stop:
            starter_inference_manager("stop", report)