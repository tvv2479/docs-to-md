"""Build and validate portable Document Packages.

The module provides article package creation and book registration. The
chapter-processing API is added in a later implementation phase.

The module deliberately does not run Marker, Surya, OCR, or any other model.
It consumes the in-memory result produced by ``postprocess_markdown()``.

Public API implemented in this phase:
    build_article_package(...)
    register_book(...)

Python: 3.10+
"""

from __future__ import annotations

import copy
import hashlib
import json
import mimetypes
import os
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence
from urllib.parse import unquote, quote, urlsplit

__all__ = [
    "DocumentPackageError",
    "DocumentPackageConflictError",
    "DocumentPackageValidationError",
    "build_article_package",
    "register_book",
]

# Markdown comments are created by markdown_postprocessor.py.
_ELEMENT_COMMENT_RE = re.compile(
    r"<!--\s*element_id\s*:\s*(?P<element_id>[^\s]+)\s*-->",
    flags=re.IGNORECASE,
)

# Deliberately supports the normal Markdown image syntax emitted by Marker.
# Parentheses inside a destination should be URL-escaped in Markdown.
_MARKDOWN_IMAGE_RE = re.compile(
    r"(?P<prefix>!\[(?P<alt>(?:\\.|[^\]])*)\]\()"
    r"(?P<target><[^>]+>|(?:\\.|[^)\s])+?)"
    r"(?P<title>\s+(?:\"[^\"]*\"|'[^']*'|\([^)]*\)))?"
    r"(?P<suffix>\))"
)

_EXTERNAL_SCHEME_RE = re.compile(r"^(?:https?:|data:)", re.IGNORECASE)
_WINDOWS_DRIVE_RE = re.compile(r"^[a-zA-Z]:")
_SAFE_COMPONENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class DocumentPackageError(RuntimeError):
    """Base exception for Document Package errors."""


class DocumentPackageConflictError(DocumentPackageError):
    """Raised when a package already exists and overwrite is disabled."""


class DocumentPackageValidationError(DocumentPackageError):
    """Raised when required package validation checks fail."""

    def __init__(
        self,
        message: str,
        *,
        validation: dict[str, Any],
        staging_dir: Path,
    ) -> None:
        super().__init__(message)
        self.validation = validation
        self.staging_dir = staging_dir


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_component(value: Any, *, field_name: str) -> str:
    """Validate an identifier used as a single filesystem path component."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    value = value.strip()
    if not _SAFE_COMPONENT_RE.fullmatch(value) or value in {".", ".."}:
        raise ValueError(
            f"Unsafe {field_name}={value!r}. Use only letters, digits, '.', '_' and '-'."
        )
    return value


def _as_path(value: str | os.PathLike[str], *, field_name: str) -> Path:
    if not isinstance(value, (str, os.PathLike)):
        raise TypeError(f"{field_name} must be a path-like value")
    return Path(value).expanduser().resolve()


def _is_relative_to(path: Path, parent: Path) -> bool:
    """Python 3.10-compatible Path.is_relative_to()."""
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _normalise_relative_path(value: Any, *, field_name: str) -> str:
    """Return a safe POSIX-style relative path; reject traversal/absolute paths."""
    if not isinstance(value, (str, os.PathLike)):
        raise TypeError(f"{field_name} must be a string or path-like value")

    raw = str(value).strip().replace("\\", "/")
    raw = unquote(raw)
    if not raw:
        raise ValueError(f"{field_name} cannot be empty")
    if raw.startswith("/") or _WINDOWS_DRIVE_RE.match(raw):
        raise ValueError(f"{field_name} must be relative: {value!r}")

    parts = [part for part in PurePosixPath(raw).parts if part not in {"", "."}]
    if not parts or any(part == ".." for part in parts):
        raise ValueError(f"{field_name} contains an unsafe path: {value!r}")

    return PurePosixPath(*parts).as_posix()


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _copy_file_with_sha256(source: Path, destination: Path) -> str:
    """Copy a file and calculate SHA-256 in the same read pass."""
    if not source.is_file():
        raise FileNotFoundError(f"Source PDF does not exist: {source}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with source.open("rb") as src, destination.open("wb") as dst:
        while True:
            chunk = src.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            dst.write(chunk)
        dst.flush()
        os.fsync(dst.fileno())
    return digest.hexdigest()


def _get_pdf_page_count(pdf_path: Path) -> int:
    """Get a PDF page count using the ``pymupdf`` import, with pypdf as fallback."""
    errors: list[str] = []

    try:
        import pymupdf  # type: ignore[import-not-found]

        with pymupdf.open(str(pdf_path)) as document:
            count = int(document.page_count)
        if count < 1:
            raise ValueError("PDF has no pages")
        return count
    except Exception as exc:  # noqa: BLE001 - report both available backends
        errors.append(f"PyMuPDF: {exc}")

    try:
        from pypdf import PdfReader  # type: ignore[import-not-found]

        reader = PdfReader(str(pdf_path), strict=False)
        count = len(reader.pages)
        if count < 1:
            raise ValueError("PDF has no pages")
        return count
    except Exception as exc:  # noqa: BLE001 - report both available backends
        errors.append(f"pypdf: {exc}")

    raise DocumentPackageError(
        f"Cannot read PDF page count for {pdf_path}. " + " | ".join(errors)
    )


def _prepare_staging(storage_root: Path) -> tuple[Path, Path]:
    """Create a unique job directory and its package staging directory."""
    jobs_root = storage_root / "work" / "package_build"
    jobs_root.mkdir(parents=True, exist_ok=True)

    job_dir = jobs_root / f"job_{uuid.uuid4().hex}"
    package_stage = job_dir / "package"
    package_stage.mkdir(parents=True, exist_ok=False)
    return job_dir, package_stage


def _atomic_publish(
    staged_package: Path,
    final_package: Path,
    *,
    overwrite: bool,
    job_dir: Path,
) -> None:
    """Publish a staged package, rolling back an old version on failure."""
    final_package.parent.mkdir(parents=True, exist_ok=True)

    if final_package.exists() and not overwrite:
        raise DocumentPackageConflictError(
            f"Document Package already exists: {final_package}. "
            "Pass overwrite=True to replace it explicitly."
        )

    backup: Path | None = None
    if final_package.exists():
        backup = job_dir / "previous_package_backup"
        if backup.exists():
            shutil.rmtree(backup)
        final_package.replace(backup)

    try:
        staged_package.replace(final_package)
    except Exception:
        if backup is not None and backup.exists() and not final_package.exists():
            backup.replace(final_package)
        raise

    # The caller removes job_dir after successful publication. Keeping the
    # backup until then means an unexpected cleanup failure does not destroy it.


# ---------------------------------------------------------------------------
# Postprocessor contract and resource preparation
# ---------------------------------------------------------------------------


def _validate_postprocessed_input(postprocessed: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(postprocessed, Mapping):
        raise TypeError("postprocessed must be a mapping returned by postprocess_markdown()")

    required = ("markdown_text", "elements", "assets", "merged_json_data", "document_id")
    missing = [key for key in required if key not in postprocessed]
    if missing:
        raise ValueError(
            "postprocessed is missing required fields: " + ", ".join(missing)
        )

    markdown_text = postprocessed["markdown_text"]
    elements = postprocessed["elements"]
    assets = postprocessed["assets"]
    merged_json_data = postprocessed["merged_json_data"]
    document_id = postprocessed["document_id"]

    if not isinstance(markdown_text, str):
        raise TypeError("postprocessed['markdown_text'] must be str")
    if not isinstance(elements, list):
        raise TypeError("postprocessed['elements'] must be list[dict]")
    if not all(isinstance(item, Mapping) for item in elements):
        raise TypeError("Every item in postprocessed['elements'] must be a mapping")
    if not isinstance(assets, Mapping):
        raise TypeError("postprocessed['assets'] must be a mapping[str, bytes]")
    if not isinstance(merged_json_data, Mapping):
        raise TypeError("postprocessed['merged_json_data'] must be a mapping")

    document_id = _safe_component(document_id, field_name="document_id")
    unit_id = postprocessed.get("unit_id") or document_id
    unit_id = _safe_component(unit_id, field_name="unit_id")

    if unit_id != document_id:
        raise ValueError(
            "Article package expects unit_id == document_id. "
            f"Received document_id={document_id!r}, unit_id={unit_id!r}."
        )

    copied_elements = copy.deepcopy(list(elements))
    asset_bytes: dict[str, bytes] = {}
    for key, value in assets.items():
        relative_path = _normalise_relative_path(key, field_name="asset path")
        if not isinstance(value, (bytes, bytearray, memoryview)):
            raise TypeError(f"Asset {key!r} must contain bytes")
        if relative_path in asset_bytes:
            raise ValueError(f"Duplicate normalized asset path: {relative_path}")
        asset_bytes[relative_path] = bytes(value)

    return {
        "markdown_text": markdown_text,
        "elements": copied_elements,
        "assets": asset_bytes,
        "merged_json_data": dict(merged_json_data),
        "document_id": document_id,
        "unit_id": unit_id,
        "report": copy.deepcopy(postprocessed.get("report", {})),
    }


def _asset_lookup(asset_paths: Sequence[str], available_assets: Mapping[str, bytes]) -> list[str]:
    """Resolve element asset paths to keys in the postprocessor asset mapping."""
    resolved: list[str] = []
    by_basename: dict[str, list[str]] = {}
    for key in available_assets:
        by_basename.setdefault(PurePosixPath(key).name.casefold(), []).append(key)

    for source_path in asset_paths:
        try:
            normalized = _normalise_relative_path(source_path, field_name="element asset path")
        except (TypeError, ValueError):
            continue

        if normalized in available_assets:
            resolved.append(normalized)
            continue

        basename_matches = by_basename.get(PurePosixPath(normalized).name.casefold(), [])
        if len(basename_matches) == 1:
            resolved.append(basename_matches[0])

    # Preserve order but avoid duplicate references.
    return list(dict.fromkeys(resolved))


def _rewrite_markdown_image_links(
    markdown_text: str,
    available_assets: Mapping[str, bytes],
) -> tuple[str, dict[str, str], list[str]]:
    """Rewrite Markdown image links to paths relative to markdown/document.md."""
    source_to_uri = {key: f"images/{key}" for key in available_assets}
    by_basename: dict[str, list[str]] = {}
    for key in available_assets:
        by_basename.setdefault(PurePosixPath(key).name.casefold(), []).append(key)

    referenced_asset_keys: list[str] = []

    def replace(match: re.Match[str]) -> str:
        raw_target = match.group("target")
        target = raw_target[1:-1] if raw_target.startswith("<") and raw_target.endswith(">") else raw_target
        target = target.replace(r"\ ", " ")
        target_path = unquote(target)

        if _EXTERNAL_SCHEME_RE.match(target_path):
            return match.group(0)

        # Query strings/fragments are not part of the stored asset filename.
        split = urlsplit(target_path)
        path_part = split.path
        try:
            normalized = _normalise_relative_path(path_part, field_name="Markdown image path")
        except (TypeError, ValueError):
            return match.group(0)

        asset_key = normalized if normalized in available_assets else None
        if asset_key is None:
            basename_matches = by_basename.get(PurePosixPath(normalized).name.casefold(), [])
            if len(basename_matches) == 1:
                asset_key = basename_matches[0]

        if asset_key is None:
            # Keep the original target; validation will report an unresolved link.
            return match.group(0)

        referenced_asset_keys.append(asset_key)
        # URL-encode spaces and other unsafe characters while preserving folders.
        markdown_target = "../" + quote(source_to_uri[asset_key], safe="/._-~")
        return (
            match.group("prefix")
            + markdown_target
            + (match.group("title") or "")
            + match.group("suffix")
        )

    rewritten = _MARKDOWN_IMAGE_RE.sub(replace, markdown_text)
    return rewritten, source_to_uri, list(dict.fromkeys(referenced_asset_keys))


def _walk_marker_nodes(value: Any):
    """Yield Marker-like nodes recursively, preserving tree traversal order."""
    if isinstance(value, Mapping):
        if "block_type" in value or "id" in value:
            yield value
        children = value.get("children")
        if isinstance(children, list):
            for child in children:
                yield from _walk_marker_nodes(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_marker_nodes(child)


def _index_marker_nodes(merged_json_data: Mapping[str, Any]) -> dict[str, list[Mapping[str, Any]]]:
    index: dict[str, list[Mapping[str, Any]]] = {}
    for node in _walk_marker_nodes(merged_json_data):
        node_id = node.get("id")
        if node_id is None:
            continue
        index.setdefault(str(node_id), []).append(node)
    return index


def _as_string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return [str(item) for item in value if item is not None]
    return []


def _build_final_elements(
    elements: list[dict[str, Any]],
    available_assets: Mapping[str, bytes],
    merged_json_data: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, bytes], list[str], list[str]]:
    """Convert source asset_paths into package-relative assets and saveable tables."""
    marker_index = _index_marker_nodes(merged_json_data)
    table_files: dict[str, bytes] = {}
    warnings: list[str] = []
    errors: list[str] = []
    final_elements: list[dict[str, Any]] = []

    for element in elements:
        final_element = copy.deepcopy(dict(element))
        element_id = _safe_component(final_element.get("element_id"), field_name="element_id")

        original_asset_paths = _as_string_list(final_element.pop("asset_paths", []))
        # Keep the original references, exactly as received, for traceability.
        final_element["source_asset_paths"] = original_asset_paths

        resource_refs: list[dict[str, str]] = []
        resolved_asset_keys = _asset_lookup(original_asset_paths, available_assets)
        unresolved_element_assets = [
            source_path
            for source_path in original_asset_paths
            if not _asset_lookup([source_path], available_assets)
        ]
        if unresolved_element_assets:
            errors.append(
                f"Element {element_id!r} references image assets that are missing "
                f"from postprocessed['assets']: {unresolved_element_assets!r}."
            )

        for asset_key in resolved_asset_keys:
            media_type = mimetypes.guess_type(asset_key)[0] or "application/octet-stream"
            resource_refs.append(
                {
                    "role": "image",
                    "uri": f"images/{asset_key}",
                    "media_type": media_type,
                }
            )

        source_ids = _as_string_list(final_element.get("source_element_ids"))
        marker_tables: list[str] = []
        for source_id in source_ids:
            for node in marker_index.get(source_id, []):
                if str(node.get("block_type") or "") != "Table":
                    continue
                html_value = node.get("html")
                if isinstance(html_value, str) and html_value.strip():
                    marker_tables.append(html_value)

        element_type = str(final_element.get("element_type") or "").casefold()
        source_types = {item.casefold() for item in _as_string_list(final_element.get("source_block_types"))}
        is_table_element = (
            "table" in element_type
            or "table" in source_types
            or bool(marker_tables)
        )

        if is_table_element:
            if marker_tables:
                # A composite postprocessor element may refer to more than one
                # Marker table node. Preserve each HTML fragment in source order.
                table_html = "\n\n".join(dict.fromkeys(marker_tables))
                table_name = f"{element_id}.html"
                table_files[table_name] = table_html.encode("utf-8")
                resource_refs.append(
                    {
                        "role": "structured_data",
                        "uri": f"tables/{table_name}",
                        "media_type": "text/html",
                    }
                )
            else:
                warnings.append(
                    f"Table element {element_id!r} has no HTML table node in merged_json_data."
                )

        final_element["assets"] = resource_refs
        final_elements.append(final_element)

    return final_elements, table_files, warnings, errors


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _validate_package(
    package_root: Path,
    *,
    source_page_count: int,
    elements: Sequence[Mapping[str, Any]],
    warnings: Sequence[str],
    initial_errors: Sequence[str] = (),
) -> dict[str, Any]:
    errors: list[str] = list(initial_errors)
    validation_warnings = list(warnings)

    source_pdf = package_root / "source" / "original.pdf"
    markdown_path = package_root / "markdown" / "document.md"
    elements_path = package_root / "metadata" / "elements.json"

    if not source_pdf.is_file() or source_pdf.stat().st_size == 0:
        errors.append("Source PDF is missing or empty.")
    if not markdown_path.is_file():
        errors.append("Markdown file is missing.")
    if not elements_path.is_file():
        errors.append("elements.json is missing.")

    markdown_text = ""
    stored_elements: list[dict[str, Any]] = []

    if markdown_path.is_file():
        try:
            markdown_text = markdown_path.read_text(encoding="utf-8")
        except OSError as exc:
            errors.append(f"Markdown cannot be read: {exc}")

    if elements_path.is_file():
        try:
            loaded = json.loads(elements_path.read_text(encoding="utf-8"))
            if not isinstance(loaded, list) or not all(isinstance(item, dict) for item in loaded):
                errors.append("elements.json root must be a list of objects.")
            else:
                stored_elements = loaded
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"elements.json is invalid or unreadable: {exc}")

    element_ids: list[str] = []
    for index, element in enumerate(stored_elements):
        element_id = element.get("element_id")
        if not isinstance(element_id, str) or not element_id:
            errors.append(f"Element at index {index} has no valid element_id.")
            continue
        element_ids.append(element_id)

    duplicate_ids = sorted({item for item in element_ids if element_ids.count(item) > 1})
    if duplicate_ids:
        errors.append("Duplicate element_id values: " + ", ".join(duplicate_ids))

    markdown_ids = _ELEMENT_COMMENT_RE.findall(markdown_text)
    if markdown_ids != element_ids:
        errors.append(
            "Markdown element_id comments do not match elements.json in the same order and count. "
            f"Markdown={len(markdown_ids)}, elements={len(element_ids)}."
        )

    missing_assets: list[str] = []
    for match in _MARKDOWN_IMAGE_RE.finditer(markdown_text):
        raw_target = match.group("target")
        target = raw_target[1:-1] if raw_target.startswith("<") and raw_target.endswith(">") else raw_target
        target = unquote(target)
        if _EXTERNAL_SCHEME_RE.match(target):
            continue
        split = urlsplit(target)
        if not split.path:
            continue
        try:
            relative = _normalise_relative_path(
                str((markdown_path.parent / unquote(split.path)).resolve().relative_to(package_root.resolve())),
                field_name="resolved Markdown image path",
            )
        except (ValueError, OSError):
            missing_assets.append(target)
            continue
        image_path = package_root / Path(relative)
        if not image_path.is_file():
            missing_assets.append(target)

    if missing_assets:
        errors.append("Unresolved Markdown image links: " + ", ".join(sorted(set(missing_assets))))

    resource_count = 0
    for element in stored_elements:
        for resource in element.get("assets") or []:
            if not isinstance(resource, Mapping):
                errors.append(f"Invalid resource reference in element {element.get('element_id')!r}.")
                continue
            uri = resource.get("uri")
            if not isinstance(uri, str):
                errors.append(f"Resource URI is missing in element {element.get('element_id')!r}.")
                continue
            try:
                normalized_uri = _normalise_relative_path(uri, field_name="resource URI")
            except (TypeError, ValueError):
                errors.append(f"Unsafe resource URI {uri!r} in element {element.get('element_id')!r}.")
                continue
            resource_path = package_root / Path(normalized_uri)
            if not _is_relative_to(resource_path.resolve(), package_root.resolve()):
                errors.append(f"Resource URI escapes package root: {uri!r}.")
            elif not resource_path.is_file():
                errors.append(f"Resource file does not exist: {uri!r}.")
            else:
                resource_count += 1

    for element in stored_elements:
        unit_page_number = element.get("unit_page_number")
        source_page_number = element.get("source_pdf_page_number")

        if unit_page_number is not None:
            if not isinstance(unit_page_number, int) or not (1 <= unit_page_number <= source_page_count):
                errors.append(
                    f"Invalid unit_page_number={unit_page_number!r} for element {element.get('element_id')!r}."
                )
                continue
        if source_page_number is not None:
            if not isinstance(source_page_number, int) or source_page_number != unit_page_number:
                errors.append(
                    f"Article source_pdf_page_number must equal unit_page_number for element "
                    f"{element.get('element_id')!r}; got {source_page_number!r} and {unit_page_number!r}."
                )

    image_count = sum(
        1
        for path in (package_root / "images").rglob("*")
        if path.is_file()
    ) if (package_root / "images").exists() else 0
    table_count = sum(
        1
        for path in (package_root / "tables").rglob("*")
        if path.is_file()
    ) if (package_root / "tables").exists() else 0

    if errors:
        status = "failed"
    elif validation_warnings:
        status = "passed_with_warnings"
    else:
        status = "passed"

    return {
        "status": status,
        "element_count": len(stored_elements),
        "image_count": image_count,
        "table_count": table_count,
        "resource_count": resource_count,
        "missing_assets": len(missing_assets),
        "warnings": validation_warnings,
        "errors": errors,
        "checked_at": _utc_now(),
    }


# ---------------------------------------------------------------------------
# Book registration helpers
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    """Calculate SHA-256 for an existing file without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while True:
            chunk = file.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _prepare_book_registration(book_config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate BOOK_CONFIG and calculate page ranges before creating files."""
    if not isinstance(book_config, Mapping):
        raise TypeError("book_config must be a mapping")

    document_id = _safe_component(book_config.get("document_id"), field_name="document_id")
    title = book_config.get("title")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("book_config['title'] must be a non-empty string")

    source_pdf_path = _as_path(
        book_config.get("source_pdf_path"),
        field_name="book_config['source_pdf_path']",
    )
    if not source_pdf_path.is_file():
        raise FileNotFoundError(f"Original book PDF does not exist: {source_pdf_path}")

    source_page_count = _get_pdf_page_count(source_pdf_path)

    chapters_input = book_config.get("chapters")
    if not isinstance(chapters_input, list) or not chapters_input:
        raise ValueError("book_config['chapters'] must be a non-empty list")

    chapters: list[dict[str, Any]] = []
    chapter_ids: set[str] = set()
    orders: set[int] = set()

    for index, chapter_config in enumerate(chapters_input):
        if not isinstance(chapter_config, Mapping):
            raise TypeError(f"chapters[{index}] must be a mapping")

        chapter_id = _safe_component(
            chapter_config.get("chapter_id"),
            field_name=f"chapters[{index}].chapter_id",
        )
        if chapter_id in chapter_ids:
            raise ValueError(f"Duplicate chapter_id: {chapter_id!r}")
        chapter_ids.add(chapter_id)

        order = chapter_config.get("order")
        if isinstance(order, bool) or not isinstance(order, int) or order < 1:
            raise ValueError(f"chapters[{index}].order must be a positive integer")
        if order in orders:
            raise ValueError(f"Duplicate chapter order: {order}")
        orders.add(order)

        chapter_title = chapter_config.get("title")
        if not isinstance(chapter_title, str) or not chapter_title.strip():
            raise ValueError(f"chapters[{index}].title must be a non-empty string")

        pdf_path = _as_path(
            chapter_config.get("pdf_path"),
            field_name=f"chapters[{index}].pdf_path",
        )
        if not pdf_path.is_file():
            raise FileNotFoundError(f"Chapter PDF does not exist: {pdf_path}")

        source_page_start = chapter_config.get("source_page_start")
        if (
            isinstance(source_page_start, bool)
            or not isinstance(source_page_start, int)
            or source_page_start < 1
        ):
            raise ValueError(
                f"chapters[{index}].source_page_start must be a positive integer"
            )

        page_count = _get_pdf_page_count(pdf_path)
        source_page_end = source_page_start + page_count - 1

        if source_page_end > source_page_count:
            raise ValueError(
                f"Chapter {chapter_id!r} covers source pages "
                f"{source_page_start}-{source_page_end}, but the original book has "
                f"only {source_page_count} pages."
            )

        chapters.append(
            {
                "chapter_id": chapter_id,
                "order": order,
                "title": chapter_title.strip(),
                "pdf_path": pdf_path,
                "source_page_start": source_page_start,
                "source_page_end": source_page_end,
                "page_count": page_count,
                "source_uri": f"chapters/{chapter_id}/source/chapter.pdf",
            }
        )

    # Ranges may contain gaps, but two chapter PDFs must not claim the same
    # physical page in the original book.
    by_page_range = sorted(
        chapters,
        key=lambda chapter: (chapter["source_page_start"], chapter["source_page_end"]),
    )
    previous: dict[str, Any] | None = None
    for chapter in by_page_range:
        if previous is not None and chapter["source_page_start"] <= previous["source_page_end"]:
            raise ValueError(
                "Chapter page ranges overlap: "
                f"{previous['chapter_id']} ({previous['source_page_start']}-"
                f"{previous['source_page_end']}) and "
                f"{chapter['chapter_id']} ({chapter['source_page_start']}-"
                f"{chapter['source_page_end']})."
            )
        previous = chapter

    chapters.sort(key=lambda chapter: chapter["order"])

    return {
        "document_id": document_id,
        "title": title.strip(),
        "source_pdf_path": source_pdf_path,
        "source_page_count": source_page_count,
        "chapters": chapters,
    }


def _validate_book_package(book_root: Path) -> dict[str, Any]:
    """Validate the registered book's source files, page ranges, and manifest."""
    errors: list[str] = []
    warnings: list[str] = []
    manifest_path = book_root / "book_manifest.json"

    if not book_root.is_dir():
        errors.append("Book package directory is missing.")
    if not manifest_path.is_file():
        errors.append("book_manifest.json is missing.")
        manifest: dict[str, Any] = {}
    else:
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError("Manifest root must be a JSON object")
            manifest = loaded
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            errors.append(f"book_manifest.json is invalid or unreadable: {exc}")
            manifest = {}

    if manifest.get("schema_version") != 1:
        errors.append("Unsupported or missing book manifest schema_version.")
    if manifest.get("document_type") != "book":
        errors.append("book_manifest.json document_type must be 'book'.")
    try:
        _safe_component(manifest.get("document_id"), field_name="manifest document_id")
    except (TypeError, ValueError) as exc:
        errors.append(f"Invalid book manifest document_id: {exc}")

    source_page_count = 0
    source_info = manifest.get("source")
    if not isinstance(source_info, Mapping):
        errors.append("Book manifest source section is missing or invalid.")
        source_info = {}

    source_uri = source_info.get("uri")
    source_path: Path | None = None
    if isinstance(source_uri, str):
        try:
            safe_uri = _normalise_relative_path(source_uri, field_name="book source URI")
            if safe_uri != "source/original.pdf":
                raise ValueError("book source URI must be 'source/original.pdf'")
            if source_info.get("filename") != "original.pdf":
                raise ValueError("book source filename must be 'original.pdf'")
            source_path = book_root / Path(safe_uri)
            if not _is_relative_to(source_path.resolve(), book_root.resolve()):
                raise ValueError("source URI escapes book package")
        except (TypeError, ValueError, OSError) as exc:
            errors.append(f"Invalid book source URI: {exc}")
    else:
        errors.append("Book manifest source URI is missing.")

    if source_path is not None:
        if not source_path.is_file() or source_path.stat().st_size == 0:
            errors.append("Original book PDF is missing or empty.")
        else:
            try:
                source_page_count = _get_pdf_page_count(source_path)
                expected_page_count = source_info.get("page_count")
                if expected_page_count != source_page_count:
                    errors.append(
                        "Original book page count differs from book_manifest.json: "
                        f"{source_page_count} != {expected_page_count}."
                    )
                expected_hash = source_info.get("sha256")
                if expected_hash and _sha256_file(source_path) != expected_hash:
                    errors.append("Original book SHA-256 does not match book_manifest.json.")
            except Exception as exc:  # noqa: BLE001 - validation aggregates errors
                errors.append(f"Cannot validate original book PDF: {exc}")

    chapters = manifest.get("chapters")
    if not isinstance(chapters, list) or not chapters:
        errors.append("Book manifest chapters must be a non-empty list.")
        chapters = []

    seen_ids: set[str] = set()
    seen_orders: set[int] = set()
    page_ranges: list[tuple[int, int, str]] = []

    for index, chapter in enumerate(chapters):
        if not isinstance(chapter, Mapping):
            errors.append(f"Chapter record at index {index} is not an object.")
            continue

        chapter_id = chapter.get("chapter_id")
        if not isinstance(chapter_id, str) or not chapter_id:
            errors.append(f"Chapter record at index {index} has no chapter_id.")
            chapter_id = f"<index:{index}>"
        elif chapter_id in seen_ids:
            errors.append(f"Duplicate chapter_id in manifest: {chapter_id!r}.")
        else:
            seen_ids.add(chapter_id)

        order = chapter.get("order")
        if isinstance(order, bool) or not isinstance(order, int) or order < 1:
            errors.append(f"Chapter {chapter_id!r} has an invalid order.")
        elif order in seen_orders:
            errors.append(f"Duplicate chapter order in manifest: {order}.")
        else:
            seen_orders.add(order)

        start = chapter.get("source_page_start")
        end = chapter.get("source_page_end")
        count = chapter.get("page_count")
        if (
            isinstance(start, bool) or not isinstance(start, int)
            or isinstance(end, bool) or not isinstance(end, int)
            or isinstance(count, bool) or not isinstance(count, int)
            or start < 1 or end < start or count != end - start + 1
        ):
            errors.append(f"Chapter {chapter_id!r} has an invalid source page range.")
        else:
            if source_page_count and end > source_page_count:
                errors.append(
                    f"Chapter {chapter_id!r} ends beyond the original book page count."
                )
            page_ranges.append((start, end, chapter_id))

        allowed_statuses = {"pending", "processing", "failed", "needs_review", "completed"}
        if chapter.get("status") not in allowed_statuses:
            errors.append(f"Chapter {chapter_id!r} has an invalid status.")

        source = chapter.get("source")
        if not isinstance(source, Mapping):
            errors.append(f"Chapter {chapter_id!r} source section is missing.")
            continue
        uri = source.get("uri")
        if not isinstance(uri, str):
            errors.append(f"Chapter {chapter_id!r} source URI is missing.")
            continue
        try:
            safe_uri = _normalise_relative_path(uri, field_name="chapter source URI")
            expected_uri = f"chapters/{chapter_id}/source/chapter.pdf"
            if safe_uri != expected_uri:
                raise ValueError(f"chapter source URI must be {expected_uri!r}")
            if source.get("filename") != "chapter.pdf":
                raise ValueError("chapter source filename must be 'chapter.pdf'")
            chapter_pdf = book_root / Path(safe_uri)
            if not _is_relative_to(chapter_pdf.resolve(), book_root.resolve()):
                raise ValueError("chapter source URI escapes book package")
            if not chapter_pdf.is_file() or chapter_pdf.stat().st_size == 0:
                errors.append(f"Chapter PDF is missing or empty: {uri}")
            else:
                actual_count = _get_pdf_page_count(chapter_pdf)
                if actual_count != count:
                    errors.append(
                        f"Chapter {chapter_id!r} page count differs from manifest: "
                        f"{actual_count} != {count}."
                    )
                expected_hash = source.get("sha256")
                if expected_hash and _sha256_file(chapter_pdf) != expected_hash:
                    errors.append(f"Chapter {chapter_id!r} SHA-256 does not match manifest.")
        except (TypeError, ValueError, OSError, DocumentPackageError) as exc:
            errors.append(f"Cannot validate chapter {chapter_id!r} PDF: {exc}")

    page_ranges.sort(key=lambda item: (item[0], item[1]))
    for previous, current in zip(page_ranges, page_ranges[1:]):
        if current[0] <= previous[1]:
            errors.append(
                f"Chapter page ranges overlap: {previous[2]!r} and {current[2]!r}."
            )

    return {
        "status": "failed" if errors else ("passed_with_warnings" if warnings else "passed"),
        "chapter_count": len(chapters),
        "source_page_count": source_page_count,
        "warnings": warnings,
        "errors": errors,
        "checked_at": _utc_now(),
    }


def _summarize_registered_chapters(chapters: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return a compact public summary without exposing local source paths."""
    return [
        {
            "chapter_id": chapter.get("chapter_id"),
            "order": chapter.get("order"),
            "title": chapter.get("title"),
            "source_page_start": chapter.get("source_page_start"),
            "source_page_end": chapter.get("source_page_end"),
            "page_count": chapter.get("page_count"),
            "status": chapter.get("status"),
        }
        for chapter in chapters
    ]


def _verify_existing_book_registration(
    book_root: Path,
    plan: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Check whether an existing package is exactly the same registration."""
    validation = _validate_book_package(book_root)
    if validation["status"] == "failed":
        raise DocumentPackageConflictError(
            "A book package with this document_id already exists, but it failed "
            "integrity validation. register_book() will not modify it. "
            f"Errors: {'; '.join(validation['errors'])}"
        )

    manifest_path = book_root / "book_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    differences: list[str] = []
    if manifest.get("document_id") != plan["document_id"]:
        differences.append("document_id")
    if manifest.get("title") != plan["title"]:
        differences.append("title")

    stored_source = manifest.get("source", {})
    source_path = plan["source_pdf_path"]
    try:
        input_source_hash = _sha256_file(source_path)
    except OSError as exc:
        raise DocumentPackageError(f"Cannot hash original book PDF: {exc}") from exc
    if stored_source.get("page_count") != plan["source_page_count"]:
        differences.append("original PDF page count")
    if stored_source.get("sha256") != input_source_hash:
        differences.append("original PDF SHA-256")

    stored_chapters = manifest.get("chapters", [])
    stored_by_id = {
        item.get("chapter_id"): item
        for item in stored_chapters
        if isinstance(item, Mapping)
    }
    planned_by_id = {item["chapter_id"]: item for item in plan["chapters"]}

    if set(stored_by_id) != set(planned_by_id):
        differences.append("chapter IDs or chapter composition")

    for chapter_id in sorted(set(stored_by_id) & set(planned_by_id)):
        stored = stored_by_id[chapter_id]
        planned = planned_by_id[chapter_id]
        stored_source_info = stored.get("source", {})

        expected_fields = {
            "order": planned["order"],
            "title": planned["title"],
            "source_page_start": planned["source_page_start"],
            "source_page_end": planned["source_page_end"],
            "page_count": planned["page_count"],
        }
        for field, expected_value in expected_fields.items():
            if stored.get(field) != expected_value:
                differences.append(f"chapter {chapter_id!r} {field}")

        if stored_source_info.get("page_count", planned["page_count"]) != planned["page_count"]:
            differences.append(f"chapter {chapter_id!r} PDF page count")

        try:
            input_chapter_hash = _sha256_file(planned["pdf_path"])
        except OSError as exc:
            raise DocumentPackageError(
                f"Cannot hash source PDF for chapter {chapter_id!r}: {exc}"
            ) from exc
        if stored_source_info.get("sha256") != input_chapter_hash:
            differences.append(f"chapter {chapter_id!r} PDF SHA-256")

    if differences:
        unique_differences = list(dict.fromkeys(differences))
        raise DocumentPackageConflictError(
            "A book with this document_id is already registered, but the supplied "
            "configuration or source files differ: "
            + ", ".join(unique_differences)
            + ". The existing package was left unchanged."
        )

    return manifest, validation


# ---------------------------------------------------------------------------
# Public API: book registration
# ---------------------------------------------------------------------------


def register_book(
    book_config: Mapping[str, Any],
    storage_root: str | os.PathLike[str],
) -> dict[str, Any]:
    """Register a book and its prepared chapter PDFs in shared storage.

    The function does not split a source PDF or process chapters. It copies the
    original book and every user-prepared chapter PDF into a new book package,
    calculates physical page ranges, writes ``book_manifest.json`` and validates
    the staged package before atomic publication.

    Repeating the same registration is idempotent: existing chapter statuses
    and processing results are preserved. A different configuration or source
    file is rejected; this function never overwrites an existing book package.

    Args:
        book_config: Mapping with ``document_id``, ``title``, ``source_pdf_path``
            and a non-empty ``chapters`` list. Each chapter requires
            ``chapter_id``, ``order``, ``title``, ``pdf_path`` and
            ``source_page_start``.
        storage_root: Shared storage root, e.g. ``E:/rag_storage``.

    Returns:
        ``status``, ``document_id``, ``book_root``, ``manifest_path``,
        registered chapter summaries, ``validation`` and ``idempotent``.

    Raises:
        DocumentPackageConflictError: The book ID is already registered with
            a different configuration, or the existing package is invalid.
        DocumentPackageValidationError: The staged registration fails validation;
            the staging directory is preserved for diagnosis.
        DocumentPackageError: A source PDF cannot be read or copied.
    """
    plan = _prepare_book_registration(book_config)
    storage_path = _as_path(storage_root, field_name="storage_root")
    books_root = storage_path / "documents" / "books"
    final_book = books_root / plan["document_id"]

    # A repeated registration must verify both the new inputs and the stored
    # package. It must not recreate the package or reset any chapter statuses.
    if final_book.exists():
        manifest, validation = _verify_existing_book_registration(final_book, plan)
        return {
            "status": "registered",
            "document_id": plan["document_id"],
            "book_root": final_book,
            "manifest_path": final_book / "book_manifest.json",
            "chapters": _summarize_registered_chapters(manifest.get("chapters", [])),
            "validation": validation,
            "idempotent": True,
        }

    job_dir, package_stage = _prepare_staging(storage_path)
    try:
        source_uri = "source/original.pdf"
        source_sha256 = _copy_file_with_sha256(
            plan["source_pdf_path"],
            package_stage / Path(source_uri),
        )

        chapter_records: list[dict[str, Any]] = []
        for chapter in plan["chapters"]:
            chapter_id = chapter["chapter_id"]
            chapter_root = package_stage / "chapters" / chapter_id
            chapter_source_path = package_stage / Path(chapter["source_uri"])
            chapter_sha256 = _copy_file_with_sha256(
                chapter["pdf_path"],
                chapter_source_path,
            )

            # Prepare the complete chapter directory layout. Result files will
            # be added later by build_chapter_package().
            for directory in ("markdown", "metadata", "images", "tables"):
                (chapter_root / directory).mkdir(parents=True, exist_ok=True)

            chapter_records.append(
                {
                    "chapter_id": chapter_id,
                    "order": chapter["order"],
                    "title": chapter["title"],
                    "source": {
                        "uri": chapter["source_uri"],
                        "filename": "chapter.pdf",
                        "sha256": chapter_sha256,
                        "page_count": chapter["page_count"],
                    },
                    "source_page_start": chapter["source_page_start"],
                    "source_page_end": chapter["source_page_end"],
                    "page_count": chapter["page_count"],
                    "status": "pending",
                    "last_completed_stage": "registered",
                    "processing": None,
                    "artifacts": None,
                    "validation": None,
                    "last_error": None,
                }
            )

        manifest: dict[str, Any] = {
            "schema_version": 1,
            "document_id": plan["document_id"],
            "document_type": "book",
            "title": plan["title"],
            "created_at": _utc_now(),
            "source": {
                "uri": source_uri,
                "filename": "original.pdf",
                "page_count": plan["source_page_count"],
                "sha256": source_sha256,
            },
            "chapters": chapter_records,
        }
        _write_json(package_stage / "book_manifest.json", manifest)

        validation = _validate_book_package(package_stage)
        if validation["status"] == "failed":
            _write_json(job_dir / "validation.json", validation)
            raise DocumentPackageValidationError(
                "Book registration did not pass validation. "
                f"Staging files were preserved at: {job_dir}",
                validation=validation,
                staging_dir=job_dir,
            )

        # Make sure the manifest is readable before publishing the directory.
        json.loads((package_stage / "book_manifest.json").read_text(encoding="utf-8"))
        _atomic_publish(
            package_stage,
            final_book,
            overwrite=False,
            job_dir=job_dir,
        )
        shutil.rmtree(job_dir, ignore_errors=True)

        return {
            "status": "registered",
            "document_id": plan["document_id"],
            "book_root": final_book,
            "manifest_path": final_book / "book_manifest.json",
            "chapters": _summarize_registered_chapters(chapter_records),
            "validation": validation,
            "idempotent": False,
        }

    except DocumentPackageValidationError:
        raise
    except Exception as exc:
        try:
            if job_dir.exists() and not (job_dir / "validation.json").exists():
                (job_dir / "error.txt").write_text(
                    f"{type(exc).__name__}: {exc}\n",
                    encoding="utf-8",
                )
        except OSError:
            pass
        if isinstance(exc, DocumentPackageError):
            raise
        raise DocumentPackageError(
            f"Failed to register book {plan['document_id']!r}: {exc}. "
            f"Staging files (if created) are preserved at: {job_dir}"
        ) from exc


# ---------------------------------------------------------------------------
# Public API: article package
# ---------------------------------------------------------------------------


def build_article_package(
    source_pdf_path: str | os.PathLike[str],
    postprocessed: Mapping[str, Any],
    storage_root: str | os.PathLike[str],
    title: str,
    processing_engine: str = "Marker + Surya",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Create, validate, and publish an article Document Package.

    Args:
        source_pdf_path: Path to the original source PDF.
        postprocessed: In-memory result from ``postprocess_markdown()``. The
            current Document Package contract requires ``elements``,
            ``document_id`` and ``unit_id`` in addition to the standard outputs.
        storage_root: Root of the shared document storage, e.g. ``E:/rag_storage``.
        title: Human-readable article title.
        processing_engine: Name/version of the extraction pipeline actually used.
        overwrite: Replace an existing package only when explicitly True.

    Returns:
        A dictionary containing status, IDs, published paths and validation.

    Raises:
        DocumentPackageConflictError: The target package exists and overwrite=False.
        DocumentPackageValidationError: Required validation failed. The staging
            directory is preserved and exposed as ``exc.staging_dir``.
        DocumentPackageError: Source PDF or package I/O operation failed.
    """
    source_path = _as_path(source_pdf_path, field_name="source_pdf_path")
    if not source_path.is_file():
        raise FileNotFoundError(f"Source PDF does not exist: {source_path}")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("title must be a non-empty string")
    if not isinstance(processing_engine, str) or not processing_engine.strip():
        raise ValueError("processing_engine must be a non-empty string")
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be bool")

    prepared = _validate_postprocessed_input(postprocessed)
    document_id = prepared["document_id"]
    storage_path = _as_path(storage_root, field_name="storage_root")

    articles_root = storage_path / "documents" / "articles"
    final_package = articles_root / document_id
    if final_package.exists() and not overwrite:
        raise DocumentPackageConflictError(
            f"Article package already exists: {final_package}. "
            "Pass overwrite=True to replace it explicitly."
        )

    job_dir, package_stage = _prepare_staging(storage_path)
    validation: dict[str, Any] | None = None

    try:
        page_count = _get_pdf_page_count(source_path)
        source_hash = _copy_file_with_sha256(
            source_path,
            package_stage / "source" / "original.pdf",
        )

        (package_stage / "markdown").mkdir(parents=True, exist_ok=True)
        (package_stage / "metadata").mkdir(parents=True, exist_ok=True)

        # Save image assets exactly once in the package.
        for relative_asset_path, payload in prepared["assets"].items():
            image_path = package_stage / "images" / Path(relative_asset_path)
            image_path.parent.mkdir(parents=True, exist_ok=True)
            image_path.write_bytes(payload)

        # Build final per-element resource references and extract table HTML.
        final_elements, table_files, resource_warnings, resource_errors = _build_final_elements(
            prepared["elements"],
            prepared["assets"],
            prepared["merged_json_data"],
        )
        for filename, payload in table_files.items():
            table_path = package_stage / "tables" / filename
            table_path.parent.mkdir(parents=True, exist_ok=True)
            table_path.write_bytes(payload)

        final_markdown, _, _ = _rewrite_markdown_image_links(
            prepared["markdown_text"],
            prepared["assets"],
        )
        markdown_file = package_stage / "markdown" / "document.md"
        markdown_file.write_text(final_markdown, encoding="utf-8")

        elements_file = package_stage / "metadata" / "elements.json"
        _write_json(elements_file, final_elements)

        # Ensure the generated metadata can be serialized before validation.
        # (This also rejects NaN/Infinity values that are not valid JSON.)
        manifest: dict[str, Any] = {
            "schema_version": 1,
            "document_id": document_id,
            "document_type": "article",
            "title": title.strip(),
            "created_at": _utc_now(),
            "source": {
                "uri": "source/original.pdf",
                "filename": "original.pdf",
                "page_count": page_count,
                "sha256": source_hash,
            },
            "processing_unit": {
                "unit_id": prepared["unit_id"],
                "unit_type": "article",
                "source_page_start": 1,
                "source_page_end": page_count,
                "page_count": page_count,
            },
            "artifacts": {
                "markdown": "markdown/document.md",
                "elements": "metadata/elements.json",
                "image_count": len(prepared["assets"]),
                "table_count": len(table_files),
                "descriptions_count": 0,
            },
            "processing": {
                "engine": processing_engine.strip(),
                "status": "processing",
            },
            "validation": {
                "status": "pending",
                "element_count": len(final_elements),
                "missing_assets": 0,
                "warnings": [],
            },
        }

        # The source document is an article, so its physical and unit page
        # numbers are identical. The full check is performed against the copy.
        validation = _validate_package(
            package_stage,
            source_page_count=page_count,
            elements=final_elements,
            warnings=resource_warnings,
            initial_errors=resource_errors,
        )
        manifest["validation"] = {
            "status": validation["status"],
            "element_count": validation["element_count"],
            "missing_assets": validation["missing_assets"],
            "warnings": validation["warnings"],
        }

        if validation["status"] == "failed":
            manifest["processing"]["status"] = "failed"
            _write_json(package_stage / "manifest.json", manifest)
            _write_json(job_dir / "validation.json", validation)
            raise DocumentPackageValidationError(
                "Article Document Package did not pass validation. "
                f"Staging files were preserved at: {job_dir}",
                validation=validation,
                staging_dir=job_dir,
            )

        manifest["processing"]["status"] = "completed"
        manifest["completed_at"] = _utc_now()
        _write_json(package_stage / "manifest.json", manifest)

        # Validate the final manifest as valid JSON before publication.
        json.loads((package_stage / "manifest.json").read_text(encoding="utf-8"))

        _atomic_publish(
            package_stage,
            final_package,
            overwrite=overwrite,
            job_dir=job_dir,
        )

        # Publication succeeded. Remove only this job directory; do not touch
        # any other files under work/.
        shutil.rmtree(job_dir, ignore_errors=True)

        return {
            "status": "completed",
            "document_id": document_id,
            "package_root": final_package,
            "manifest_path": final_package / "manifest.json",
            "validation": validation,
        }

    except DocumentPackageValidationError:
        raise
    except Exception as exc:
        # Preserve the job directory for diagnosis. Record an error summary
        # when the failure was not already captured by validation.
        try:
            if job_dir.exists() and not (job_dir / "validation.json").exists():
                (job_dir / "error.txt").write_text(
                    f"{type(exc).__name__}: {exc}\n",
                    encoding="utf-8",
                )
        except OSError:
            pass
        # Keep the specific exception type when possible; otherwise wrap I/O
        # and unexpected build errors with the staging path.
        if isinstance(exc, DocumentPackageError):
            raise
        raise DocumentPackageError(
            f"Failed to build article package {document_id!r}: {exc}. "
            f"Staging files (if created) are preserved at: {job_dir}"
        ) from exc
