"""Предварительная обработка PDF: диагностика шрифтов/CMap и консервативное исправление кодировки Unicode.

Препроцессор намеренно отделен от Marker. Он никогда не перезаписывает исходный PDF-файл. 
Препроцессор сканирует все шрифтовые ресурсы, сообщает о подозрительных записях ToUnicode и 
применяет только те профили исправления, которые прошли явную проверку и чьи структурные 
защитные механизмы соответствуют текущему PDF-файлу.

Требования:
    pip install pymupdf

Базовое использование:
    from pdf_preprocessor import preprocess_pdf

    prep = preprocess_pdf(PDF_PATH, output=False)
    result = extract_pdf(prep["pdf_bytes"], artifact_dict=artifact_dict, output=False)

Важное ограничение:
    PDF-файл, как правило, не содержит достаточно информации для определения предполагаемого 
    символа Юникода для произвольного некорректного глифа. Сопоставление U+FFFD, отсутствие 
    записи ToUnicode или необычная ширина глифа свидетельствуют о проблеме, а не подтверждают 
    предполагаемую замену. Неизвестные случаи сообщаются для оптического распознавания символов 
    или проверки человеком, а не предполагаются.
"""

from __future__ import annotations

import io
import json
import logging
import re
import shutil
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

# import fitz
import pymupdf

LOGGER = logging.getLogger("pdf_preprocessor")

# ---------------------------------------------------------------------------
# Проверенные профили исправления из диагностической статьи, использованной при разработке.
# ---------------------------------------------------------------------------
# Это примеры в универсальном механизме правил, а не глобальные предположения для каждого шрифта. 
# Новые случаи следует добавлять только после визуального подтверждения/распознавания текста.
#
# Profile 1: В MinionMathSymbols код 0x88 был явно сопоставлен с U+FFFD;
# визуальный осмотр подтвердил, что этот глиф — «=».
# Profile 2: Шрифт MinionPro-Regular2 (тип Type1), отсутствует однобайтовая таблица ToUnicode CMap для кода 0x2B; 
# анализ трассировки выявил характерный широкий глиф «T/Th» (GID 43) наряду с обычным глифом «T» (GID 48);
# Profile 3: В шрифте MinionPro-It (формат Type1, кодировка WinAnsiEncoding) отсутствует однобайтовый код 0x1B;
# в тестовой статье было визуально подтверждено, что этот глиф представляет собой лигатуру «Th».

DEFAULT_REPAIR_RULES: tuple[dict[str, Any], ...] = (
    {
        "id": "verified_minion_math_88_equals",
        "font_regex": r"MinionMathSymbols",
        "source_code": "88",
        "action": "replace",
        "expected_unicode": "FFFD",
        "replacement_unicode": "003D",
        "required_codespace": ["88", "98"],
    },
    {
        "id": "verified_minionpro_th_ligature_2b",
        "font_regex": r"MinionPro-Regular2",
        "required_subtype": "Type1",
        "required_encoding_regex": r"WinAnsiEncoding",
        "source_code": "2B",
        "action": "add",
        "expected_missing": True,
        "replacement_unicode": "00540068",
        "required_codespace": ["01", "59"],
        "required_glyph_width_anomaly": {
            "unicode": "0054",
            "min_ratio": 1.45,
            "required_glyph_ids": [43, 48],
        },
    },
    {
        "id": "verified_minionpro_it_th_ligature_1b",
        "font_regex": r"^MinionPro-It$",
        "required_subtype": "Type1",
        "required_encoding_regex": r"WinAnsiEncoding",
        "source_code": "1B",
        "action": "add",
        "expected_missing": True,
        "replacement_unicode": "00540068",
        "required_codespace": ["01", "40"],
    },
)


# ---------------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------------


def _strip_subset_prefix(name: str) -> str:
    """Remove a six-uppercase-letter PDF subset prefix (ABCDEF+FontName)."""
    return re.sub(r"^[A-Z]{6}\+", "", str(name or ""))


def _xref_value(doc: pymupdf.Document, xref: int, key: str) -> tuple[str, str]:
    try:
        return doc.xref_get_key(xref, key)
    except Exception:
        return "null", "null"


def _extract_xref(value: str) -> int | None:
    match = re.search(r"(\d+)\s+\d+\s+R", str(value))
    return int(match.group(1)) if match else None


def _decode_utf16_hex(hex_value: str) -> str:
    raw = bytes.fromhex(hex_value)
    if len(raw) % 2:
        # Malformed ToUnicode target; preserve a visible marker in diagnostics.
        return ""
    try:
        return raw.decode("utf-16-be")
    except UnicodeDecodeError:
        return ""


def _unicode_hex_to_text(hex_value: str) -> str:
    try:
        return _decode_utf16_hex(hex_value)
    except ValueError:
        return ""


def _format_unicode(text: str) -> str:
    return " ".join(f"U+{ord(char):04X}" for char in text)


# ---------------------------------------------------------------------------
# Парсер ToUnicode CMap
# ---------------------------------------------------------------------------


def parse_tounicode_cmap(cmap_text: str) -> dict[str, Any]:
    """Parse the useful subset of a PDF ToUnicode CMap.

    Supports codespacerange, bfchar, and bfrange (including array destinations).
    Source codes are returned as uppercase hex strings without angle brackets.
    Destination values are Unicode strings, which may contain multiple chars
    (e.g. one source code mapping to the ligature "Th").

    Mapping operators are processed in document order so a later explicit
    bfchar override correctly supersedes an earlier bfrange mapping.
    """
    mappings: dict[str, str] = {}
    codespaces: list[dict[str, str]] = []
    malformed: list[str] = []

    for block in re.findall(
        r"begincodespacerange(.*?)endcodespacerange", cmap_text, flags=re.S
    ):
        for start, end in re.findall(
            r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", block
        ):
            codespaces.append({"start": start.upper(), "end": end.upper()})

    operator_pattern = re.compile(
        r"begin(bfchar|bfrange)(.*?)end\1", flags=re.S
    )
    for operator_match in operator_pattern.finditer(cmap_text):
        operator, block = operator_match.groups()

        if operator == "bfchar":
            for src, dst in re.findall(
                r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", block
            ):
                decoded = _unicode_hex_to_text(dst)
                if decoded:
                    mappings[src.upper()] = decoded
                else:
                    malformed.append(f"bfchar <{src}> <{dst}>")
            continue

        # bfrange with explicit array destinations.
        array_pattern = re.compile(
            r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*\[(.*?)\]",
            flags=re.S,
        )
        array_spans: list[tuple[int, int]] = []
        for match in array_pattern.finditer(block):
            start_hex, end_hex, array_body = match.groups()
            start = int(start_hex, 16)
            end = int(end_hex, 16)
            array_spans.append(match.span())
            src_width = len(start_hex)
            destinations = re.findall(r"<([0-9A-Fa-f]+)>", array_body)
            for offset, dst in enumerate(destinations):
                source_value = start + offset
                if source_value > end:
                    break
                source = f"{source_value:0{src_width}X}"
                decoded = _unicode_hex_to_text(dst)
                if decoded:
                    mappings[source] = decoded
                else:
                    malformed.append(f"bfrange array source <{source}> dest <{dst}>")

        # bfrange with sequential destinations. Mask array-form ranges first.
        sequential_block = block
        for begin, finish in reversed(array_spans):
            sequential_block = (
                sequential_block[:begin]
                + (" " * (finish - begin))
                + sequential_block[finish:]
            )

        sequential_pattern = re.compile(
            r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>"
        )
        for match in sequential_pattern.finditer(sequential_block):
            start_hex, end_hex, dest_hex = match.groups()
            start = int(start_hex, 16)
            end = int(end_hex, 16)
            dest_raw = bytes.fromhex(dest_hex)
            src_width = len(start_hex)
            if len(dest_raw) % 2:
                malformed.append(match.group(0))
                continue
            dest_start = int.from_bytes(dest_raw, "big")
            dest_width = len(dest_raw)
            if end - start > 8192:
                malformed.append(f"large bfrange not expanded: {match.group(0)}")
                continue
            for source_value in range(start, end + 1):
                source = f"{source_value:0{src_width}X}"
                dest_value = dest_start + (source_value - start)
                try:
                    dst_bytes = dest_value.to_bytes(dest_width, "big")
                    decoded = dst_bytes.decode("utf-16-be")
                except (OverflowError, UnicodeDecodeError):
                    malformed.append(f"invalid sequential bfrange source <{source}>")
                    continue
                mappings[source] = decoded

    return {
        "mappings": mappings,
        "codespaces": codespaces,
        "malformed_entries": malformed,
    }


def _codespace_contains(
    codespaces: Sequence[Mapping[str, str]], source_code: str
) -> bool:
    source = int(source_code, 16)
    source_len = len(source_code)
    for item in codespaces:
        start_hex = item["start"]
        end_hex = item["end"]
        if len(start_hex) != source_len or len(end_hex) != source_len:
            continue
        if int(start_hex, 16) <= source <= int(end_hex, 16):
            return True
    return False


def _set_cmap_mapping(
    cmap_text: str,
    source_code: str,
    replacement_unicode_hex: str,
    *,
    allow_add: bool,
) -> tuple[str, str]:
    """Replace an existing bfchar mapping or append an overriding bfchar.

    Returns (updated_cmap, operation). If source is mapped only through bfrange,
    an explicit bfchar override is appended near endcmap.
    """
    source_code = source_code.upper()
    parsed = parse_tounicode_cmap(cmap_text)
    existing = parsed["mappings"].get(source_code)

    if existing is not None:
        old_hex = existing.encode("utf-16-be").hex().upper()
        # Replace the exact source/target pair inside bfchar, if present.
        bfchar_pattern = re.compile(
            r"(beginbfchar.*?<\s*" + re.escape(source_code)
            + r"\s*>\s*)<\s*" + re.escape(old_hex)
            + r"\s*>",
            flags=re.S | re.I,
        )
        updated, count = bfchar_pattern.subn(
            lambda m: m.group(1) + f"<{replacement_unicode_hex.upper()}>",
            cmap_text,
            count=1,
        )
        if count:
            return updated, "replaced_bfchar"

        # Existing mapping came from a bfrange: later explicit bfchar override.
        if not allow_add:
            raise ValueError(
                f"Source code {source_code} is mapped through a non-bfchar CMap entry"
            )
        insertion = (
            "\n1 beginbfchar\n"
            f"<{source_code}> <{replacement_unicode_hex.upper()}>\n"
            "endbfchar\n"
        )
        if "endcmap" not in cmap_text:
            raise ValueError("CMap has no endcmap marker")
        return cmap_text.replace("endcmap", insertion + "endcmap", 1), "added_override"

    if not allow_add:
        raise ValueError(f"Source code {source_code} is not mapped")

    if not _codespace_contains(parsed["codespaces"], source_code):
        raise ValueError(
            f"Source code {source_code} is outside the CMap code-space ranges"
        )

    insertion = (
        "\n1 beginbfchar\n"
        f"<{source_code}> <{replacement_unicode_hex.upper()}>\n"
        "endbfchar\n"
    )
    if "endcmap" not in cmap_text:
        raise ValueError("CMap has no endcmap marker")
    return cmap_text.replace("endcmap", insertion + "endcmap", 1), "added_bfchar"


# ---------------------------------------------------------------------------
# PDF resource inventory and text-trace diagnostics
# ---------------------------------------------------------------------------


def _trace_inventory(doc: pymupdf.Document) -> dict[str, Any]:
    """Collect per-font text-trace statistics and anomalous glyph widths."""
    fonts: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "pages": set(),
            "glyphs_by_unicode": defaultdict(lambda: defaultdict(list)),
            "replacement_chars": [],
            "char_count": 0,
        }
    )

    for page_index, page in enumerate(doc):
        try:
            spans = page.get_texttrace()
        except Exception as exc:
            LOGGER.warning("get_texttrace failed on page %s: %s", page_index + 1, exc)
            continue

        for span in spans:
            raw_font_name = str(span.get("font", ""))
            font_name = _strip_subset_prefix(raw_font_name)
            entry = fonts[font_name]
            entry["pages"].add(page_index + 1)

            for char_item in span.get("chars", []):
                if len(char_item) < 4:
                    continue
                unicode_value, glyph_id, _origin, bbox = char_item[:4]
                try:
                    char_text = chr(int(unicode_value))
                except (ValueError, TypeError, OverflowError):
                    char_text = ""
                try:
                    width = max(0.0, float(bbox[2]) - float(bbox[0]))
                except Exception:
                    width = 0.0

                entry["char_count"] += 1
                if char_text == "\uFFFD":
                    entry["replacement_chars"].append({
                        "page": page_index + 1,
                        "glyph_id": int(glyph_id),
                        "bbox": [round(float(v), 3) for v in bbox],
                    })

                entry["glyphs_by_unicode"][f"{ord(char_text):04X}" if char_text else "UNKNOWN"][str(int(glyph_id))].append(width)

    result: dict[str, Any] = {}
    for font_name, entry in fonts.items():
        glyph_stats: dict[str, Any] = {}
        anomalies: list[dict[str, Any]] = []

        for unicode_hex, glyph_groups in entry["glyphs_by_unicode"].items():
            groups = {}
            all_widths = [w for values in glyph_groups.values() for w in values if w > 0]
            baseline = statistics.median(all_widths) if all_widths else 0.0

            for gid, widths in glyph_groups.items():
                valid = [w for w in widths if w > 0]
                median_width = statistics.median(valid) if valid else 0.0
                groups[gid] = {
                    "count": len(widths),
                    "median_width": round(median_width, 4),
                    "widths": [round(w, 4) for w in widths[:25]],
                }
                if baseline > 0 and median_width > 0:
                    ratio = median_width / baseline
                    if ratio >= 1.45 or ratio <= 0.55:
                        anomalies.append({
                            "unicode": unicode_hex,
                            "glyph_id": int(gid),
                            "median_width": round(median_width, 4),
                            "font_unicode_median_width": round(baseline, 4),
                            "ratio": round(ratio, 3),
                            "count": len(widths),
                        })

            glyph_stats[unicode_hex] = groups

        result[font_name] = {
            "pages": sorted(entry["pages"]),
            "char_count": entry["char_count"],
            "replacement_chars": entry["replacement_chars"],
            "glyphs_by_unicode": glyph_stats,
            "glyph_width_anomalies": anomalies,
        }

    return result


def _font_inventory(doc: pymupdf.Document, trace: dict[str, Any]) -> list[dict[str, Any]]:
    """Inventory all unique font XREFs used by any page."""
    inventory: dict[int, dict[str, Any]] = {}

    for page_index, page in enumerate(doc):
        try:
            page_fonts = page.get_fonts(full=True)
        except Exception as exc:
            LOGGER.warning("Could not list fonts on page %s: %s", page_index + 1, exc)
            continue

        for item in page_fonts:
            if not item:
                continue
            xref = int(item[0] or 0)
            if xref <= 0:
                continue

            ext = str(item[1] if len(item) > 1 else "")
            subtype = str(item[2] if len(item) > 2 else "")
            basefont_raw = str(item[3] if len(item) > 3 else "")
            resource_name = str(item[4] if len(item) > 4 else "")
            encoding = str(item[5] if len(item) > 5 else "")
            basefont = _strip_subset_prefix(basefont_raw)

            record = inventory.setdefault(xref, {
                "xref": xref,
                "extension": ext,
                "subtype": subtype,
                "basefont_raw": basefont_raw,
                "basefont": basefont,
                "resource_names": set(),
                "pages": set(),
                "encoding": encoding,
                "font_object": "",
                "tounicode_xref": None,
                "tounicode_status": "missing",
                "cmap": None,
                "replacement_mappings": [],
                "missing_codes_in_codespace": [],
                "trace": trace.get(basefont, {}),
                "descendant_fonts": [],
                "cid_to_gid_map": None,
            })
            record["resource_names"].add(resource_name)
            record["pages"].add(page_index + 1)

    for record in inventory.values():
        xref = record["xref"]
        try:
            record["font_object"] = doc.xref_object(xref, compressed=False)
        except Exception:
            record["font_object"] = ""

        kind, value = _xref_value(doc, xref, "ToUnicode")
        cmap_xref = _extract_xref(value) if kind == "xref" else None
        record["tounicode_xref"] = cmap_xref

        if cmap_xref:
            try:
                cmap_bytes = doc.xref_stream(cmap_xref)
                cmap_text = cmap_bytes.decode("latin-1")
                parsed = parse_tounicode_cmap(cmap_text)
                record["cmap"] = {
                    "raw_text": cmap_text,
                    "mappings": parsed["mappings"],
                    "codespaces": parsed["codespaces"],
                    "malformed_entries": parsed["malformed_entries"],
                }
                record["tounicode_status"] = "parsed"
                record["replacement_mappings"] = [
                    {"source_code": code, "unicode": "FFFD"}
                    for code, text in parsed["mappings"].items()
                    if "\uFFFD" in text
                ]

                # Report gaps only; a missing source code is not automatically
                # an error because a CMap need not map every code in its space.
                gaps: list[str] = []
                for space in parsed["codespaces"]:
                    start_hex, end_hex = space["start"], space["end"]
                    if len(start_hex) != len(end_hex) or len(start_hex) > 2:
                        continue
                    start, end = int(start_hex, 16), int(end_hex, 16)
                    if end - start <= 1024:
                        for code_value in range(start, end + 1):
                            code = f"{code_value:0{len(start_hex)}X}"
                            if code not in parsed["mappings"]:
                                gaps.append(code)
                record["missing_codes_in_codespace"] = gaps[:256]
                record["missing_codes_count"] = len(gaps)
            except Exception as exc:
                record["tounicode_status"] = f"unreadable: {exc!r}"
        else:
            record["tounicode_status"] = "missing_or_not_xref"

        kind, value = _xref_value(doc, xref, "DescendantFonts")
        descendants = re.findall(r"(\d+)\s+\d+\s+R", value) if kind == "array" else []
        record["descendant_fonts"] = [int(v) for v in descendants]
        for child_xref in record["descendant_fonts"]:
            child_kind, child_value = _xref_value(doc, child_xref, "CIDToGIDMap")
            record["cid_to_gid_map"] = {
                "kind": child_kind,
                "value": child_value,
                "xref": _extract_xref(child_value) if child_kind == "xref" else None,
            }

    return list(inventory.values())


def _rule_matches_font(rule: Mapping[str, Any], font: Mapping[str, Any]) -> bool:
    pattern = rule.get("font_regex")
    if pattern and not re.search(str(pattern), str(font.get("basefont", "")), re.I):
        return False
    subtype = rule.get("required_subtype")
    if subtype and str(font.get("subtype", "")).lower() != str(subtype).lower():
        return False
    encoding_pattern = rule.get("required_encoding_regex")
    if encoding_pattern and not re.search(
        str(encoding_pattern), str(font.get("encoding", "")), re.I
    ):
        return False
    required_space = rule.get("required_codespace")
    if required_space:
        parsed = font.get("cmap") or {}
        wanted = [str(x).upper() for x in required_space]
        if not any(
            item.get("start", "").upper() == wanted[0]
            and item.get("end", "").upper() == wanted[1]
            for item in parsed.get("codespaces", [])
        ):
            return False

    required_anomaly = rule.get("required_glyph_width_anomaly")
    if required_anomaly:
        trace = font.get("trace") or {}
        unicode_hex = str(required_anomaly.get("unicode", "0054")).upper()
        glyphs = trace.get("glyphs_by_unicode", {}).get(unicode_hex, {})
        required_ids = {str(v) for v in required_anomaly.get("required_glyph_ids", [])}
        if not required_ids.issubset(set(glyphs)):
            return False
        widths = [
            float(item.get("median_width", 0))
            for item in glyphs.values()
            if float(item.get("median_width", 0)) > 0
        ]
        if len(widths) < 2:
            return False
        ratio = max(widths) / min(widths)
        if ratio < float(required_anomaly.get("min_ratio", 1.45)):
            return False

    return True


def _apply_repair_rules(
    doc: pymupdf.Document,
    fonts: list[dict[str, Any]],
    rules: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    changes: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    patched_cmap_xrefs: dict[int, str] = {}

    for font in fonts:
        cmap = font.get("cmap")
        if not cmap or not font.get("tounicode_xref"):
            continue

        for rule in rules:
            if not _rule_matches_font(rule, font):
                continue

            source_code = str(rule.get("source_code", "")).upper().replace("0X", "")
            replacement_unicode = str(rule.get("replacement_unicode", "")).upper()
            action = str(rule.get("action", "")).lower()
            rule_id = str(rule.get("id", "unnamed_rule"))
            cmap_xref = int(font["tounicode_xref"])
            effective_cmap_text = patched_cmap_xrefs.get(cmap_xref, cmap["raw_text"])
            effective_mappings = parse_tounicode_cmap(effective_cmap_text)["mappings"]
            current_text = effective_mappings.get(source_code)
            expected_unicode = rule.get("expected_unicode")
            expected_missing = bool(rule.get("expected_missing", False))

            candidate = {
                "rule_id": rule_id,
                "font_xref": font["xref"],
                "font": font["basefont"],
                "resource_names": sorted(font["resource_names"]),
                "source_code": source_code,
                "current_unicode": _format_unicode(current_text) if current_text is not None else None,
                # Keep machine-readable UTF-16BE hex separately from the
                # presentation value. Verification must decode the raw hex,
                # not a display string such as "U+0054 U+0068".
                "replacement_unicode_hex": replacement_unicode,
                "replacement_unicode": _format_unicode(_unicode_hex_to_text(replacement_unicode)),
                "action": action,
            }

            if expected_missing:
                if current_text is not None:
                    candidate["status"] = "skipped_source_already_mapped"
                    candidates.append(candidate)
                    continue
            elif expected_unicode is not None:
                expected_text = _unicode_hex_to_text(str(expected_unicode))
                if current_text != expected_text:
                    candidate["status"] = "skipped_expected_mapping_mismatch"
                    candidates.append(candidate)
                    continue

            cmap_text = effective_cmap_text

            try:
                if action == "replace":
                    if current_text is None:
                        raise ValueError("Cannot replace: source code is not mapped")
                    updated_cmap, operation = _set_cmap_mapping(
                        cmap_text,
                        source_code,
                        replacement_unicode,
                        allow_add=True,
                    )
                elif action == "add":
                    if current_text is not None:
                        raise ValueError("Cannot add: source code is already mapped")
                    updated_cmap, operation = _set_cmap_mapping(
                        cmap_text,
                        source_code,
                        replacement_unicode,
                        allow_add=True,
                    )
                else:
                    raise ValueError(f"Unsupported repair action: {action}")

                patched_cmap_xrefs[cmap_xref] = updated_cmap
                candidate["status"] = "applied_in_memory"
                candidate["operation"] = operation
                changes.append(candidate)
                candidates.append(candidate)

                # Update our local view so additional rules don't use stale data.
                cmap["raw_text"] = updated_cmap
                cmap["mappings"] = parse_tounicode_cmap(updated_cmap)["mappings"]

            except Exception as exc:
                candidate["status"] = "skipped_error"
                candidate["error"] = repr(exc)
                candidates.append(candidate)
                LOGGER.warning("Repair rule %s skipped for font XREF %s: %s", rule_id, font["xref"], exc)

    # Apply CMap stream updates only after all rules have been validated.
    for cmap_xref, cmap_text in patched_cmap_xrefs.items():
        doc.update_stream(cmap_xref, cmap_text.encode("latin-1"), compress=True)

    return changes, candidates


def _summarize_fonts(fonts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary = []
    for font in fonts:
        cmap = font.get("cmap") or {}
        trace = font.get("trace") or {}
        summary.append({
            "xref": font["xref"],
            "basefont": font["basefont"],
            "basefont_raw": font["basefont_raw"],
            "subtype": font["subtype"],
            "extension": font["extension"],
            "resource_names": sorted(font["resource_names"]),
            "encoding": font["encoding"],
            "pages": sorted(font["pages"]),
            "tounicode_xref": font["tounicode_xref"],
            "tounicode_status": font["tounicode_status"],
            "codespaces": cmap.get("codespaces", []),
            "mapping_count": len(cmap.get("mappings", {})),
            "mappings_sample": [
                {
                    "source_code": code,
                    "unicode": value,
                    "unicode_points": _format_unicode(value),
                }
                for code, value in sorted(cmap.get("mappings", {}).items())[:100]
            ],
            "replacement_mappings": font.get("replacement_mappings", []),
            "missing_codes_count": font.get("missing_codes_count", 0),
            "missing_codes_sample": font.get("missing_codes_in_codespace", [])[:40],
            "malformed_cmap_entries": cmap.get("malformed_entries", []),
            "trace_char_count": trace.get("char_count", 0),
            "trace_replacement_chars": trace.get("replacement_chars", []),
            "glyph_width_anomalies": trace.get("glyph_width_anomalies", []),
            "descendant_fonts": font.get("descendant_fonts", []),
            "cid_to_gid_map": font.get("cid_to_gid_map"),
        })
    return summary


def _verify_pdf_bytes(
    pdf_bytes: bytes,
    expected_changes: Sequence[Mapping[str, Any]],
    original_page_count: int,
) -> dict[str, Any]:
    """Verify a repaired PDF directly from memory; no verification file is written."""
    checks: list[dict[str, Any]] = []
    ok = True

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as check_doc:
        page_count_ok = len(check_doc) == original_page_count
        checks.append({
            "check": "page_count_preserved",
            "ok": page_count_ok,
            "expected": original_page_count,
            "actual": len(check_doc),
        })
        ok = ok and page_count_ok

        for change in expected_changes:
            font_xref = int(change["font_xref"])
            cmap_xref = _extract_xref(
                _xref_value(check_doc, font_xref, "ToUnicode")[1]
            )
            if cmap_xref is None:
                checks.append({
                    "check": "tounicode_mapping",
                    "rule_id": change["rule_id"],
                    "ok": False,
                    "error": "ToUnicode reference missing after in-memory serialization",
                })
                ok = False
                continue

            cmap_bytes = check_doc.xref_stream(cmap_xref)
            parsed = parse_tounicode_cmap(cmap_bytes.decode("latin-1"))
            actual = parsed["mappings"].get(
                str(change["source_code"]).upper()
            )

            expected_hex = str(
                change.get("replacement_unicode_hex", "")
            ).replace(" ", "").upper()
            expected = _unicode_hex_to_text(expected_hex)
            passed = bool(expected_hex) and actual == expected

            checks.append({
                "check": "tounicode_mapping",
                "rule_id": change["rule_id"],
                "font_xref": font_xref,
                "cmap_xref": cmap_xref,
                "source_code": change["source_code"],
                "expected": _format_unicode(expected),
                "actual": _format_unicode(actual) if actual is not None else None,
                "ok": passed,
            })
            ok = ok and passed

    return {"ok": ok, "checks": checks}


def _verify_saved_pdf(
    output_pdf: Path,
    expected_changes: Sequence[Mapping[str, Any]],
    original_page_count: int,
) -> dict[str, Any]:
    """Backward-compatible path wrapper around the in-memory verifier."""
    return _verify_pdf_bytes(
        output_pdf.read_bytes(),
        expected_changes,
        original_page_count,
    )


def preprocess_pdf(
    pdf_input: str | Path | bytes | bytearray | memoryview | io.BytesIO,
    output_dir: str | Path | None = None,
    *,
    rules: Sequence[Mapping[str, Any]] | None = None,
    apply_verified_repairs: bool = True,
    save_unchanged_copy: bool = False,
    output: bool = False,
    source_name: str | None = None,
) -> dict[str, Any]:
    """Analyze and repair a PDF in memory.

    By default this function creates no output files. The processed PDF bytes
    are returned in ``result['pdf_bytes']`` and can be passed directly to
    ``extract_pdf``. Set ``output=True`` to persist the JSON report and, when
    repairs were applied (or ``save_unchanged_copy=True``), a PDF copy.

    Args:
        pdf_input: Source PDF path or PDF bytes/BytesIO.
        output_dir: Required only when output=True for non-path inputs. For a
            path input, the source directory is used when output_dir is omitted.
        rules: Verified repair profiles. Defaults to DEFAULT_REPAIR_RULES.
        apply_verified_repairs: Apply only known, guarded rules.
        save_unchanged_copy: Also save a PDF copy if no rule changed the PDF.
        output: Save report and optional processed PDF. Defaults to False.
        source_name: Optional display/name hint when pdf_input is bytes.

    Returns:
        ``pdf_bytes``, ``pdf_path`` (when a saved/original path is available),
        ``report``, ``report_path`` (only when output=True), ``modified`` and
        ``status``. The source PDF is never overwritten.

    Notes:
        * No intermediate PDF or JSON is written when output=False.
        * PyMuPDF performs all CMap edits and verification in memory.
        * Unknown font problems are reported, never guessed.
    """
    source_path: Path | None = None
    if isinstance(pdf_input, (str, Path)):
        source_path = Path(pdf_input).expanduser().resolve()
        if not source_path.is_file():
            raise FileNotFoundError(f"PDF not found: {source_path}")
        if source_path.suffix.lower() != ".pdf":
            raise ValueError(f"Expected a PDF file, got: {source_path}")
        source_bytes = source_path.read_bytes()
        source_label = str(source_path)
        stem = source_path.stem
    elif isinstance(pdf_input, io.BytesIO):
        source_bytes = pdf_input.getvalue()
        source_label = source_name or "document.pdf"
        stem = Path(source_label).stem
    elif isinstance(pdf_input, (bytes, bytearray, memoryview)):
        source_bytes = bytes(pdf_input)
        source_label = source_name or "document.pdf"
        stem = Path(source_label).stem
    else:
        raise TypeError(
            "pdf_input must be a filesystem path, bytes, bytearray, memoryview or io.BytesIO"
        )

    if not source_bytes:
        raise ValueError("The input PDF is empty")

    if output:
        if output_dir is None:
            if source_path is None:
                raise ValueError(
                    "output_dir is required when output=True and pdf_input is bytes"
                )
            output_dir = source_path.parent
        output_root = Path(output_dir).expanduser().resolve()
        output_root.mkdir(parents=True, exist_ok=True)
    else:
        output_root = None

    rule_set = list(
        DEFAULT_REPAIR_RULES if rules is None else rules
    )

    with pymupdf.open(stream=source_bytes, filetype="pdf") as doc:
        if doc.needs_pass:
            raise PermissionError(
                "PDF is encrypted and requires a password; preprocessing was not performed."
            )

        original_page_count = len(doc)
        trace = _trace_inventory(doc)
        fonts = _font_inventory(doc, trace)
        font_summary = _summarize_fonts(fonts)

        findings: list[dict[str, Any]] = []
        for font in fonts:
            if font.get("tounicode_status") != "parsed":
                findings.append({
                    "type": "missing_or_unreadable_tounicode",
                    "severity": "review",
                    "font_xref": font["xref"],
                    "font": font["basefont"],
                    "status": font.get("tounicode_status"),
                    "message": (
                        "No readable ToUnicode map was found. The PDF encoding may "
                        "still extract text correctly; verify before treating this as corruption."
                    ),
                })

            cmap_info = font.get("cmap") or {}
            for malformed_entry in cmap_info.get("malformed_entries", []):
                findings.append({
                    "type": "malformed_tounicode_entry",
                    "severity": "high",
                    "font_xref": font["xref"],
                    "font": font["basefont"],
                    "entry": malformed_entry,
                })

            for mapping in font.get("replacement_mappings", []):
                findings.append({
                    "type": "unicode_replacement_character",
                    "severity": "high",
                    "font_xref": font["xref"],
                    "font": font["basefont"],
                    "source_code": mapping["source_code"],
                    "message": (
                        "ToUnicode maps this code to U+FFFD; intended character "
                        "is unknown without evidence."
                    ),
                })

            if font.get("missing_codes_count", 0):
                findings.append({
                    "type": "unmapped_codes_inside_codespace",
                    "severity": "review",
                    "font_xref": font["xref"],
                    "font": font["basefont"],
                    "count": font["missing_codes_count"],
                    "sample_codes": font.get("missing_codes_in_codespace", [])[:40],
                    "message": (
                        "Code-space gaps may be unused; check actual text usage before repairing."
                    ),
                })

            trace_info = font.get("trace") or {}
            for anomaly in trace_info.get("glyph_width_anomalies", []):
                findings.append({
                    "type": "unusual_glyph_width_for_same_unicode",
                    "severity": "review",
                    "font_xref": font["xref"],
                    "font": font["basefont"],
                    **anomaly,
                    "message": (
                        "Different glyph IDs produce the same Unicode character "
                        "with unusual width differences; a ligature/substitution may be involved."
                    ),
                })

            for replacement in trace_info.get("replacement_chars", []):
                findings.append({
                    "type": "replacement_character_in_text_trace",
                    "severity": "high",
                    "font_xref": font["xref"],
                    "font": font["basefont"],
                    **replacement,
                })

        changes: list[dict[str, Any]] = []
        candidates: list[dict[str, Any]] = []

        if apply_verified_repairs and rule_set:
            changes, candidates = _apply_repair_rules(
                doc,
                fonts,
                rule_set,
            )

        # Serialize only to bytes. No intermediate PDF is written to disk.
        if changes:
            processed_bytes = doc.tobytes(
                garbage=0,
                deflate=True,
            )
            status = "repaired"
        else:
            processed_bytes = source_bytes
            status = "no_changes"

    verification = _verify_pdf_bytes(
        processed_bytes,
        changes,
        original_page_count,
    )

    if not verification["ok"]:
        raise RuntimeError(
            "In-memory PDF preprocessing verification failed: "
            + json.dumps(verification, ensure_ascii=False)
        )

    for item in candidates:
        if item.get("status") == "applied_in_memory":
            item["status"] = "applied_and_verified"

    for item in changes:
        if item.get("status") == "applied_in_memory":
            item["status"] = "applied_and_verified"

    output_pdf: Path | None = None
    report_path: Path | None = None
    if output and output_root is not None:
        should_save_pdf = bool(changes) or save_unchanged_copy
        if should_save_pdf:
            preprocessed_dir = output_root / "preprocessed"
            preprocessed_dir.mkdir(parents=True, exist_ok=True)
            output_pdf = preprocessed_dir / f"{stem}.preprocessed.pdf"
            output_pdf.write_bytes(processed_bytes)

        report_path = output_root / f"{stem}.preprocess.json"

    report = {
        "schema_version": 2,
        "source_pdf": source_label,
        "processed_pdf": str(output_pdf) if output_pdf else None,
        "processed_in_memory": True,
        "status": status,
        "modified": bool(changes),
        "page_count": original_page_count,
        "engine": "PyMuPDF",
        "engine_version": getattr(pymupdf, "VersionBind", "unknown"),
        "repair_policy": {
            "automatic_repairs": "verified_profiles_only",
            "unknown_mappings": "report_only_no_guessing",
            "source_file_overwritten": False,
            "output_enabled": bool(output),
            "rules_used": [
                str(rule.get("id", "unnamed_rule"))
                for rule in rule_set
            ],
        },
        "font_count": len(fonts),
        "fonts": font_summary,
        "findings": findings,
        "repair_candidates": candidates,
        "changes": changes,
        "verification": verification,
        "ocr_fallback": {
            "available": shutil.which("ocrmypdf") is not None,
            "command": shutil.which("ocrmypdf"),
            "recommended": bool(findings),
            "executed": False,
            "note": (
                "OCR is not run automatically. Force-OCR can rasterize pages and "
                "change layout; use it as an explicit fallback after reviewing findings."
            ),
        },
    }

    if report_path is not None:
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    if changes:
        LOGGER.info(
            "PDF preprocessing finished in memory: status=%s, fonts=%s, changes=%s",
            status,
            len(fonts),
            len(changes),
        )
    else:
        LOGGER.info(
            "PDF preprocessing finished in memory: status=%s, fonts=%s, no repairs applied",
            status,
            len(fonts),
        )

    # pdf_path is retained as a compatibility alias where meaningful.
    # Always pass pdf_bytes to pdf_extractor to avoid reading a second artifact.
    return {
        "pdf_bytes": processed_bytes,
        "pdf_path": output_pdf or (source_path if source_path and not changes else None),
        "output_pdf_path": output_pdf,
        "source_pdf": source_path or source_label,
        "report_path": report_path,
        "modified": bool(changes),
        "status": status,
        "report": report,
    }


def create_ocr_fallback_pdf(
    pdf_path: str | Path,
    output_pdf: str | Path,
    *,
    language: str = "eng",
    dpi: int = 300,
) -> dict[str, Any]:
    """Create a whole-document searchable OCR copy using OCRmyPDF.

    This is an explicit fallback, not an automatic action of preprocess_pdf().
    OCRmyPDF's --force-ocr rasterizes page content before adding an OCR text
    layer, so vector sharpness and some fine layout details may change. Keep the
    original PDF and compare output visually before using it downstream.
    Requires the external `ocrmypdf` command to be installed and on PATH.
    """
    source = Path(pdf_path).expanduser().resolve()
    destination = Path(output_pdf).expanduser().resolve()
    executable = shutil.which("ocrmypdf")
    if executable is None:
        raise RuntimeError(
            "OCRmyPDF was not found on PATH. Install OCRmyPDF and its OCR language data first."
        )
    if not source.is_file():
        raise FileNotFoundError(source)
    if source == destination:
        raise ValueError("OCR output must not overwrite the source PDF")
    if dpi < 150 or dpi > 600:
        raise ValueError("dpi must be between 150 and 600")

    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        executable,
        "--force-ocr",
        "--output-type", "pdf",
        "--image-dpi", str(dpi),
        "-l", language,
        str(source),
        str(destination),
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "OCRmyPDF failed (exit code " + str(completed.returncode) + "):\n"
            + (completed.stderr or completed.stdout or "No diagnostic output")
        )
    if not destination.is_file() or destination.stat().st_size == 0:
        raise RuntimeError("OCRmyPDF reported success but no output PDF was created")

    with pymupdf.open(source) as src_doc, pymupdf.open(destination) as out_doc:
        if len(src_doc) != len(out_doc):
            raise RuntimeError(
                f"OCR page-count mismatch: source={len(src_doc)}, output={len(out_doc)}"
            )

    return {
        "pdf_path": destination,
        "source_pdf": source,
        "command": command,
        "return_code": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "warning": (
            "Force-OCR rasterizes page contents. Visually inspect the result; "
            "do not discard the original."
        ),
    }


__all__ = [
    "DEFAULT_REPAIR_RULES",
    "create_ocr_fallback_pdf",
    "parse_tounicode_cmap",
    "preprocess_pdf",
]
