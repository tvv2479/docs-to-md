"""Подготовка Markdown-файл для перевода на русский язык вручную и восстановление 
в нём переведённого текста.

Модуль сохраняет структуру Markdown в исходном документе. Он экспортирует фрагменты 
текста, подлежащие переводу, в формат XLSX, защищает синтаксис Markdown, а затем 
вставляет переведенные фрагменты обратно в исходный документ, используя сохраненные 
смещения символов.

Typical use::

    from markdown_translation import (
        export_translation_xlsx,
        import_translation_xlsx,
    )

    export_translation_xlsx(
        markdown_text=processed_markdown,
        output_path="document_for_translation.xlsx",
    )

    translated_markdown = import_translation_xlsx(
        source_markdown=processed_markdown,
        translated_xlsx_path="document_for_translation.xlsx",
        output_path="document.ru.md",
    )

Requires ``openpyxl``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence
import warnings


_SCHEMA_VERSION = 1
_WORKSHEET_NAME = "Translation"
_HEADERS = ("ID", "Type", "Context", "English", "Russian")

# Tokens are intentionally distinctive, so a translator is less likely to
# treat them as ordinary words. Import validates that every token is preserved.
_TOKEN_RE = re.compile(r"ZXQKEEP\d{6}QXZ")

_FENCE_RE = re.compile(r"^\s{0,3}(```+|~~~+)")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+")
_LIST_RE = re.compile(r"^\s{0,3}(?:[-+*]|\d{1,3}[.)])\s+")
_PAGE_MARKER_RE = re.compile(r"^\s*\{\d+\}[-\u2010-\u2015]{5,}")
_SEPARATOR_CELL_RE = re.compile(r"^:?-{3,}:?$")
_IMAGE_ONLY_RE = re.compile(r"^\s*!\[[^\]]*]\([^)]+\)\s*$")
_HORIZONTAL_RULE_RE = re.compile(r"^\s{0,3}(?:(?:\*\s*){3,}|(?:-\s*){3,}|(?:_\s*){3,})$")
_HTML_ONLY_RE = re.compile(r"^\s*</?[A-Za-z][^>]*>\s*$")

# Protect complete constructs that should not be translated. Link labels are
# handled separately so the visible label remains available for translation.
_INLINE_CODE_RE = re.compile(r"(`+)(.*?)\1")
_IMAGE_RE = re.compile(r"!\[[^\]]*]\([^)]+\)")
_LINK_RE = re.compile(r"(?<!!)\[([^\]]+)]\(([^)]+)\)")
_HTML_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")
_URL_RE = re.compile(r"https?://[^\s)>\]]+", re.IGNORECASE)
_MARKDOWN_MARKER_RE = re.compile(r"(?<!\\)(\*\*|__|\*|_|~~|\\[`*_{}\[\]()#+.!|>-])")


@dataclass
class _Segment:
    segment_id: str
    kind: str
    context: str
    start: int
    end: int
    source_text: str
    translation_text: str
    protected: dict[str, str]


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _line_records(markdown: str) -> list[tuple[int, int, str]]:
    """Return (start, end_without_newline, line) records."""
    records: list[tuple[int, int, str]] = []
    offset = 0
    for line_with_ending in markdown.splitlines(keepends=True):
        line = line_with_ending.rstrip("\r\n")
        end = offset + len(line)
        records.append((offset, end, line))
        offset += len(line_with_ending)

    # splitlines() returns no records for an empty string, which is fine.
    return records


def _split_table_cells(line: str, absolute_start: int) -> list[tuple[int, int, str]]:
    """Return trimmed cell spans, ignoring escaped and code-contained pipes."""
    pipe_positions: list[int] = []
    in_code = False
    code_ticks = 0
    escaped = False
    index = 0

    while index < len(line):
        char = line[index]

        if escaped:
            escaped = False
            index += 1
            continue

        if char == "\\":
            escaped = True
            index += 1
            continue

        if char == "`":
            end = index
            while end < len(line) and line[end] == "`":
                end += 1
            count = end - index
            if not in_code:
                in_code = True
                code_ticks = count
            elif count == code_ticks:
                in_code = False
                code_ticks = 0
            index = end
            continue

        if char == "|" and not in_code:
            pipe_positions.append(index)

        index += 1

    boundaries = [-1, *pipe_positions, len(line)]
    cells: list[tuple[int, int, str]] = []

    for boundary_index in range(len(boundaries) - 1):
        left = boundaries[boundary_index] + 1
        right = boundaries[boundary_index + 1]

        # A leading/trailing pipe is a delimiter, not an empty cell.
        if boundary_index == 0 and left < len(line) and line[left] == "|":
            continue
        if boundary_index == len(boundaries) - 2 and right > 0 and line[right - 1] == "|":
            continue

        raw = line[left:right]
        leading = len(raw) - len(raw.lstrip())
        trailing_end = len(raw.rstrip())
        cell_start = left + leading
        cell_end = left + trailing_end

        if cell_start < cell_end:
            cells.append((
                absolute_start + cell_start,
                absolute_start + cell_end,
                line[cell_start:cell_end],
            ))

    return cells


def _is_table_separator(line: str) -> bool:
    if "|" not in line:
        return False
    cells = _split_table_cells(line, 0)
    return bool(cells) and all(
        _SEPARATOR_CELL_RE.fullmatch(cell.strip()) for _, _, cell in cells
    )


def _is_table_header(lines: Sequence[tuple[int, int, str]], index: int) -> bool:
    return (
        index + 1 < len(lines)
        and "|" in lines[index][2]
        and _is_table_separator(lines[index + 1][2])
    )


def _protect_markdown(value: str) -> tuple[str, dict[str, str]]:
    """Replace Markdown syntax and non-translatable constructs with tokens."""
    protected: dict[str, str] = {}
    counter = 0

    def keep(text: str) -> str:
        nonlocal counter
        token = f"ZXQKEEP{counter:06d}QXZ"
        counter += 1
        protected[token] = text
        return token

    text = value

    # Inline code and images are preserved as complete constructs.
    text = _INLINE_CODE_RE.sub(lambda match: keep(match.group(0)), text)
    text = _IMAGE_RE.sub(lambda match: keep(match.group(0)), text)

    # Keep link syntax and destination, but leave the visible label translatable.
    def protect_link(match: re.Match[str]) -> str:
        return (
            keep("[")
            + match.group(1)
            + keep("](" + match.group(2) + ")")
        )

    text = _LINK_RE.sub(protect_link, text)

    # HTML tags and bare URLs should not be translated.
    text = _HTML_TAG_RE.sub(lambda match: keep(match.group(0)), text)
    text = _URL_RE.sub(lambda match: keep(match.group(0)), text)

    # Preserve inline emphasis and escaped Markdown punctuation.
    text = _MARKDOWN_MARKER_RE.sub(lambda match: keep(match.group(0)), text)

    return text, protected


def _has_translatable_text(value: str) -> bool:
    """Skip empty, numeric-only, and syntax-only segments."""
    without_tokens = _TOKEN_RE.sub("", value)
    return bool(re.search(r"[^\W\d_]", without_tokens, flags=re.UNICODE))


def _make_segment(
    markdown: str,
    *,
    start: int,
    end: int,
    kind: str,
    context: str,
) -> _Segment | None:
    source_text = markdown[start:end]
    if not source_text.strip():
        return None

    translation_text, protected = _protect_markdown(source_text)
    if not _has_translatable_text(translation_text):
        return None

    return _Segment(
        segment_id="",
        kind=kind,
        context=context,
        start=start,
        end=end,
        source_text=source_text,
        translation_text=translation_text,
        protected=protected,
    )


def _extract_segments(markdown: str) -> list[_Segment]:
    lines = _line_records(markdown)
    segments: list[_Segment] = []
    index = 0
    table_number = 0
    paragraph_number = 0

    while index < len(lines):
        line_start, line_end, line = lines[index]
        stripped = line.strip()

        if not stripped:
            index += 1
            continue

        # Do not translate fenced code blocks.
        if _FENCE_RE.match(line):
            fence_match = _FENCE_RE.match(line)
            fence_marker = fence_match.group(1) if fence_match else "```"
            fence_char = fence_marker[0]
            fence_len = len(fence_marker)
            index += 1
            while index < len(lines):
                closing = re.match(
                    rf"^\s{{0,3}}{re.escape(fence_char)}{{{fence_len},}}\s*$",
                    lines[index][2],
                )
                index += 1
                if closing:
                    break
            continue

        # Markdown page markers are structural, not translation content.
        if _PAGE_MARKER_RE.match(line):
            index += 1
            continue

        # Extract every non-empty cell in a Markdown table as its own segment.
        if _is_table_header(lines, index):
            table_number += 1
            row_number = 0
            table_index = index

            while table_index < len(lines):
                row_start, _, row = lines[table_index]
                if not row.strip() or "|" not in row:
                    break

                if not _is_table_separator(row):
                    row_number += 1
                    for column_number, (cell_start, cell_end, _) in enumerate(
                        _split_table_cells(row, row_start),
                        start=1,
                    ):
                        segment = _make_segment(
                            markdown,
                            start=cell_start,
                            end=cell_end,
                            kind="table_cell",
                            context=(
                                f"Таблица {table_number}, "
                                f"строка {row_number}, столбец {column_number}"
                            ),
                        )
                        if segment:
                            segments.append(segment)
                table_index += 1

            index = table_index
            continue

        # These lines do not contain prose to translate.
        if (
            _IMAGE_ONLY_RE.match(line)
            or _HORIZONTAL_RULE_RE.match(line)
            or _HTML_ONLY_RE.match(line)
        ):
            index += 1
            continue

        heading_match = _HEADING_RE.match(line)
        list_match = _LIST_RE.match(line)

        if heading_match or list_match:
            prefix_length = (
                heading_match.end() if heading_match else list_match.end()
            )
            kind = "heading" if heading_match else "list_item"
            segment = _make_segment(
                markdown,
                start=line_start + prefix_length,
                end=line_end,
                kind=kind,
                context=f"{kind.replace('_', ' ').title()}",
            )
            if segment:
                segments.append(segment)
            index += 1
            continue

        # Collect wrapped lines of a prose paragraph into a single translation
        # row. Blank lines and structural Markdown lines end the paragraph.
        paragraph_start = line_start
        paragraph_end = line_end
        paragraph_lines = [line]
        paragraph_index = index + 1

        while paragraph_index < len(lines):
            next_start, next_end, next_line = lines[paragraph_index]
            if not next_line.strip():
                break
            if (
                _FENCE_RE.match(next_line)
                or _PAGE_MARKER_RE.match(next_line)
                or _HEADING_RE.match(next_line)
                or _LIST_RE.match(next_line)
                or _is_table_header(lines, paragraph_index)
                or _IMAGE_ONLY_RE.match(next_line)
                or _HORIZONTAL_RULE_RE.match(next_line)
                or _HTML_ONLY_RE.match(next_line)
            ):
                break

            paragraph_lines.append(next_line)
            paragraph_end = next_end
            paragraph_index += 1

        paragraph_number += 1
        segment = _make_segment(
            markdown,
            start=paragraph_start,
            end=paragraph_end,
            kind="paragraph",
            context=f"Абзац {paragraph_number}",
        )
        if segment:
            segments.append(segment)

        index = paragraph_index

    for number, segment in enumerate(segments, start=1):
        segment.segment_id = f"TR_{number:06d}"

    return segments


def _resolve_manifest_path(
    output_path: str | Path,
    manifest_path: str | Path | None,
) -> Path:
    if manifest_path is not None:
        return Path(manifest_path).expanduser().resolve()
    workbook_path = Path(output_path).expanduser().resolve()
    return workbook_path.with_suffix(".manifest.json")


def export_translation_xlsx(
    markdown_text: str,
    output_path: str | Path,
    *,
    manifest_path: str | Path | None = None,
    source_name: str | None = None,
) -> dict[str, Any]:
    """Export translatable Markdown fragments to an XLSX workbook.

    The workbook contains ID, type, context, protected English text and an
    empty Russian column. A JSON manifest is written next to the workbook by
    default and is required when importing translations.
    """
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils import get_column_letter
    except ImportError as exc:
        raise ImportError(
            "XLSX support requires openpyxl. Install it with: pip install openpyxl"
        ) from exc

    if not isinstance(markdown_text, str):
        raise TypeError("markdown_text must be str")

    workbook_path = Path(output_path).expanduser().resolve()
    manifest_file = _resolve_manifest_path(workbook_path, manifest_path)

    segments = _extract_segments(markdown_text)

    workbook_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_file.parent.mkdir(parents=True, exist_ok=True)

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = _WORKSHEET_NAME
    sheet.append(_HEADERS)

    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="345B7E")
        cell.alignment = Alignment(vertical="top", wrap_text=True)

    for segment in segments:
        sheet.append((
            segment.segment_id,
            segment.kind,
            segment.context,
            segment.translation_text,
            "",
        ))

    widths = (16, 18, 38, 72, 72)
    for column, width in enumerate(widths, start=1):
        sheet.column_dimensions[get_column_letter(column)].width = width

    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions

    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)

    workbook.save(workbook_path)

    manifest = {
        "schema_version": _SCHEMA_VERSION,
        "source_name": source_name,
        "source_sha256": _sha256(markdown_text),
        "segments": [
            {
                **asdict(segment),
            }
            for segment in segments
        ],
    }
    manifest_file.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return {
        "xlsx_path": workbook_path,
        "manifest_path": manifest_file,
        "segment_count": len(segments),
        "table_cell_count": sum(
            segment.kind == "table_cell" for segment in segments
        ),
    }


def _read_translations(
    xlsx_path: str | Path,
    fallback_column: str = "English",
) -> dict[str, str]:
    """
    Read translated text while supporting standard and Google-translated headers.

    Standard workbook:
        ID | Type | Context | English | Russian

    Google-translated workbook:
        Идентификатор | Тип | Контекст | Английский | ...
    """
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise ImportError(
            "XLSX support requires openpyxl. "
            "Install it with: pip install openpyxl"
        ) from exc

    path = Path(xlsx_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Translation XLSX not found: {path}")

    workbook = load_workbook(path, read_only=True, data_only=True)

    worksheet = workbook[_WORKSHEET_NAME] if _WORKSHEET_NAME in workbook.sheetnames else workbook.active
    rows = worksheet.iter_rows(values_only=True)

    headers_row = next(rows, None)
    if headers_row is None:
        workbook.close()
        raise ValueError("Translation workbook is empty")

    headers = [str(value).strip() if value is not None else "" for value in headers_row]

    def find_header(names: tuple[str, ...]) -> int | None:
        normalized = {name.casefold(): name.casefold() for name in names}
        for index, header in enumerate(headers):
            key = header.casefold()
            if key in normalized:
                return index
        return None

    id_index = find_header(("ID", "Идентификатор", "Id"))
    english_index = find_header((
        "English",
        "Английский",
        "Source",
        "Исходный",
    ))
    russian_index = find_header((
        "Russian",
        "Русский",
        "Russian translation",
        "Русский перевод",
        "Translation",
        "Перевод",
    ))

    if id_index is None:
        workbook.close()
        raise ValueError("Could not find the ID column")

    translations: dict[str, str] = {}

    for row_number, row in enumerate(rows, start=2):
        if not row or len(row) <= id_index:
            continue

        segment_id_value = row[id_index]
        if segment_id_value is None:
            continue

        segment_id = str(segment_id_value).strip()
        if not re.fullmatch(r"TR_\d{6}", segment_id):
            continue

        if segment_id in translations:
            workbook.close()
            raise ValueError(f"Duplicate translation ID {segment_id!r}")

        translated_value = None

        # Prefer a dedicated Russian column.
        if russian_index is not None and len(row) > russian_index:
            translated_value = row[russian_index]

        # Google may have translated the text in the English/source column
        # and left Russian/translation columns empty or absent.
        if (translated_value is None or not str(translated_value).strip()):
            if english_index is not None and len(row) > english_index:
                translated_value = row[english_index]

        translations[segment_id] = (
            "" if translated_value is None else str(translated_value).strip()
        )

    workbook.close()
    return translations


def _restore_protected_text(
    translated: str,
    protected: dict[str, str],
    segment_id: str,
) -> str:
    """Restore protected Markdown/HTML with controlled degradation."""

    emphasis_markers = {"*", "**", "_", "__", "~~"}
    expected_tokens = set(protected)
    found_tokens = _TOKEN_RE.findall(translated)
    found_set = set(found_tokens)

    if len(found_tokens) != len(found_set):
        raise ValueError(
            f"Duplicate protected token in translation {segment_id}"
        )

    unexpected = found_set - expected_tokens
    if unexpected:
        raise ValueError(
            f"Protected Markdown markers were changed in {segment_id}: "
            f"unexpected tokens: {', '.join(sorted(unexpected))}"
        )

    missing = expected_tokens - found_set
    missing_values = {
        protected[token]
        for token in missing
    }

    # HTML page anchors are not user-visible content.
    anchor_missing = any(
        re.search(r"<span\b[^>]*>", value, re.I)
        or value == "</span>"
        for value in missing_values
    )

    allowed_missing = set()
    for token in missing:
        value = protected[token]
        if value in emphasis_markers:
            allowed_missing.add(token)
        elif re.search(r"<span\b[^>]*>", value, re.I):
            allowed_missing.add(token)
        elif value == "</span>":
            allowed_missing.add(token)
        elif value == "[" or re.fullmatch(r"\]\([^)]*\)", value):
            allowed_missing.add(token)

    unsupported_missing = missing - allowed_missing
    if unsupported_missing:
        raise ValueError(
            f"Protected Markdown markers were changed in {segment_id}: "
            f"missing tokens: {', '.join(sorted(unsupported_missing))}"
        )

    if anchor_missing:
        warnings.warn(
            f"{segment_id}: HTML page anchor was removed; "
            "translated text will be imported without it.",
            RuntimeWarning,
            stacklevel=2,
        )

    restored = translated
    for token, original in protected.items():
        if token not in found_set:
            continue
        restored = restored.replace(token, original)

    return restored


    def is_link_marker(value: str) -> bool:
        return value == "[" or (
            value.startswith("](") and value.endswith(")")
        )

    missing_emphasis_styles = {
        protected[token] for token in missing
        if protected[token] in emphasis_markers
    }
    missing_link = any(
        is_link_marker(protected[token]) for token in missing
    )

    allowed_missing = {
        token for token in missing
        if protected[token] in emphasis_markers
        or is_link_marker(protected[token])
    }
    unsupported_missing = missing - allowed_missing

    if unsupported_missing:
        raise ValueError(
            f"Protected Markdown markers were changed in {segment_id}: "
            f"missing tokens: {', '.join(sorted(unsupported_missing))}"
        )

    if missing_emphasis_styles:
        warnings.warn(
            f"{segment_id}: translation removed Markdown emphasis markers "
            f"{', '.join(sorted(missing_emphasis_styles))}; affected formatting "
            "will be omitted.",
            RuntimeWarning,
            stacklevel=2,
        )

    if missing_link:
        warnings.warn(
            f"{segment_id}: translation changed link markers; the link will "
            "be converted to plain text.",
            RuntimeWarning,
            stacklevel=2,
        )

    restored = translated
    for token, original in protected.items():
        if token not in found_set:
            continue

        if (
            original in missing_emphasis_styles
            or (missing_link and is_link_marker(original))
        ):
            # Remove the surviving counterpart so no unmatched Markdown
            # delimiter or partial link syntax remains.
            restored = restored.replace(token, "")
        else:
            restored = restored.replace(token, original)

    return restored


def import_translation_xlsx(
    source_markdown: str | Path,
    translated_xlsx_path: str | Path,
    *,
    manifest_path: str | Path | None = None,
    output_path: str | Path | None = None,
    require_all_translations: bool = True,
) -> str:
    """Восстановление переводов в исходном Markdown-формате.

    Параметр ``source_markdown`` может представлять собой непосредственно строку в формате Markdown 
    или путь к файлу Markdown в кодировке UTF-8. 
    По умолчанию для каждого экспортируемого сегмента обязателен непустой перевод на русский язык. 
    Установите ``require_all_translations=False``, чтобы оставить пустые переводы без изменений.
    """
    source_path: Path | None = None
    if isinstance(source_markdown, Path):
        source_path = source_markdown.expanduser().resolve()
    elif isinstance(source_markdown, str):
        # A string naming an existing file is accepted for convenience.
        if "\n" not in source_markdown and "\r" not in source_markdown:
            try:
                candidate = Path(source_markdown).expanduser()
                if candidate.is_file():
                    source_path = candidate.resolve()
            except OSError:
                pass
    else:
        raise TypeError("source_markdown must be str or pathlib.Path")

    if source_path is not None:
        markdown = source_path.read_text(encoding="utf-8-sig")
    else:
        markdown = str(source_markdown)

    if manifest_path is None:
        manifest_file = Path(translated_xlsx_path).expanduser().resolve().with_suffix(
            ".manifest.json"
        )
    else:
        manifest_file = Path(manifest_path).expanduser().resolve()

    if not manifest_file.is_file():
        raise FileNotFoundError(f"Translation manifest not found: {manifest_file}")

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != _SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported manifest schema version: {manifest.get('schema_version')!r}"
        )
    if manifest.get("source_sha256") != _sha256(markdown):
        raise ValueError(
            "The supplied Markdown does not match the source used to create "
            "this translation workbook."
        )

    translations = _read_translations(translated_xlsx_path)
    segments = manifest.get("segments")
    if not isinstance(segments, list):
        raise ValueError("Invalid manifest: 'segments' must be an array")

    expected_ids = {str(segment["segment_id"]) for segment in segments}
    workbook_ids = set(translations)

    unknown_ids = workbook_ids - expected_ids
    if unknown_ids:
        raise ValueError(
            "The translation workbook contains unknown IDs: "
            + ", ".join(sorted(unknown_ids))
        )

    replacements: list[tuple[int, int, str, str]] = []
    untranslated: list[str] = []

    for segment in segments:
        segment_id = str(segment["segment_id"])
        translated = translations.get(segment_id, "").strip()

        if not translated:
            if require_all_translations:
                untranslated.append(segment_id)
            continue

        restored = _restore_protected_text(
            translated,
            dict(segment.get("protected") or {}),
            segment_id,
        )

        start = int(segment["start"])
        end = int(segment["end"])
        if start < 0 or end < start or end > len(markdown):
            raise ValueError(f"Invalid source offsets in manifest for {segment_id}")

        # Guard against a stale or mismatched manifest even if its hash was
        # manually copied or modified.
        if markdown[start:end] != segment["source_text"]:
            raise ValueError(
                f"Source text mismatch at {segment_id}; the Markdown was modified."
            )

        replacements.append((start, end, restored, segment_id))

    if untranslated:
        raise ValueError(
            "Translations are missing for: " + ", ".join(untranslated)
        )

    result = markdown
    for start, end, replacement, _ in sorted(replacements, reverse=True):
        result = result[:start] + replacement + result[end:]

    if output_path is not None:
        destination = Path(output_path).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(result, encoding="utf-8", newline="\n")

    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export Markdown for manual translation or import translations."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    export_parser = subparsers.add_parser(
        "export",
        help="Create an XLSX translation workbook and JSON manifest.",
    )
    export_parser.add_argument("markdown", help="Source Markdown file")
    export_parser.add_argument("xlsx", help="Output XLSX file")
    export_parser.add_argument("--manifest", help="Optional manifest JSON path")

    import_parser = subparsers.add_parser(
        "import",
        help="Import a translated XLSX workbook into Markdown.",
    )
    import_parser.add_argument("markdown", help="Original source Markdown file")
    import_parser.add_argument("xlsx", help="Translated XLSX file")
    import_parser.add_argument("output", help="Output translated Markdown file")
    import_parser.add_argument("--manifest", help="Optional manifest JSON path")
    import_parser.add_argument(
        "--allow-empty",
        action="store_true",
        help="Leave untranslated rows unchanged instead of raising an error.",
    )

    args = parser.parse_args(argv)

    if args.command == "export":
        source = Path(args.markdown).expanduser().resolve()
        markdown = source.read_text(encoding="utf-8-sig")
        result = export_translation_xlsx(
            markdown,
            args.xlsx,
            manifest_path=args.manifest,
            source_name=source.name,
        )
        print(f"XLSX:     {result['xlsx_path']}")
        print(f"Manifest: {result['manifest_path']}")
        print(f"Segments: {result['segment_count']}")
        print(f"Table cells: {result['table_cell_count']}")
        return 0

    translated = import_translation_xlsx(
        args.markdown,
        args.xlsx,
        manifest_path=args.manifest,
        output_path=args.output,
        require_all_translations=not args.allow_empty,
    )
    print(f"Markdown: {Path(args.output).expanduser().resolve()}")
    print(f"Characters: {len(translated)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())