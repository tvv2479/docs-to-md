import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")



def get_configured_path(name: str) -> Path:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"В .env или окружении не задан параметр {name}")

    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()

STORAGE_ROOT = get_configured_path("STORAGE_ROOT")

DOCUMENTS_ROOT = STORAGE_ROOT / "documents"
ARTICLES_ROOT = DOCUMENTS_ROOT / "articles"
BOOKS_ROOT = DOCUMENTS_ROOT / "books"
WORK_ROOT = STORAGE_ROOT / "work"
