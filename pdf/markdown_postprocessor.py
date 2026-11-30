"""Постпроцессор Markdown с учётом геометрических данных для результатов извлечения (Marker extraction).

Этот модуль изменяет порядок блоков Markdown, опираясь на ограничивающие рамки (bounding boxes) 
и иерархию, представленные в объединенном JSON-файле, который формирует Marker. Данный процесс 
намеренно реализован как этап постобработки: 
- он не затрагивает исходный PDF-файл, 
- не запускает повторно процедуру OCR (оптического распознавания символов) и 
- не вносит исправления в текст или числа. 
Единственное изменение в структуре контента заключается в выделении уже существующих заголовков 
в конце документа (back-matter headings) и нумерованных ссылок в отдельные блоки Markdown.

Что делает модуль?
Восстанавливает порядок элементов страницы:
- широкие элементы — таблицы, заголовки и подписи;
- содержимое левой колонки сверху вниз;
- затем содержимое правой колонки сверху вниз;
- рисунки размещаются с учётом координат из JSON.

Важные моменты:
- output=False — файлы и каталоги не создаются.
- output=True — сохраняются итоговый Markdown, JSON-отчёт и переданные изображения.
- assets передаются как словарь путь → bytes.
- Старый интерфейс с markdown_path и merged_json_path также сохранён.

Typical use
-----------

    from markdown_postprocessor import postprocess_markdown

    result = postprocess_markdown(
        markdown_path=r"materials/output/IJE.preprocessed.md",
        merged_json_path=r"materials/output/IJE.preprocessed.merged.json",
    )
    print(result["markdown_path"])

CLI
---

    python markdown_postprocessor.py input.md input.merged.json

Output files are written next to the Markdown input by default:
    <input-stem>.postprocessed.md
    <input-stem>.postprocess.json

Зависимости: только стандартная библиотека Python 3.10+.
"""


from __future__ import annotations

import argparse
import difflib
import html
import json
import logging
import re
from collections import Counter
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Mapping, Sequence

LOGGER = logging.getLogger("markdown_postprocessor")

_PAGE_MARKER_RE = re.compile(r"(?m)^(\{(?P<page>\d+)\}[-\u2010-\u2015]{5,}[^\r\n]*)\s*$")
_IMAGE_RE = re.compile(r"!\[[^\]]*\]\((?P<path>[^)]+)\)")
_MARKER_IMAGE_FILE_RE = re.compile(
    r"_page_(?P<page>\d+)_(?P<kind>Figure|Diagram|Picture)_(?P<block>\d+)\.",
    re.I,
)
_RECOVERED_IMAGE_RE = re.compile(
    r"(?:^|[/\\])pdf_page_(?P<page>\d+)_image_(?P<image>\d+)\.",
    re.I,
)
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_HTML_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")
_MD_LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\([^)]+\)")
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
_MD_REF_ESCAPED_RE = re.compile(r"\\([\[\]])")
_MD_EMPHASIS_RE = re.compile(r"(?<!\\)(\*\*|__|\*|_|~~|`)")
_LIST_PREFIX_RE = re.compile(r"^\s{0,3}(?:[-+*]|\d+[.)])\s+")

_BACKMATTER_HEADING_RE = re.compile(
    r"\*\*(?P<heading>(?:\d{1,2}\s*\.\s*)?Conclusions|Data Availability|Conflicts of Interest|Acknowledgments|References)\**",
    re.I,
)
_REFERENCE_RE = re.compile(r"(?<!\w)\[(?P<number>\d{1,3})\](?!\w)")
_REFERENCE_PAGE_START_RE = re.compile(r"^\s*(?:<span\b[^>]*>\s*</span>\s*)?\[\d{1,3}\]", re.I)


class _TextExtractor(HTMLParser):
    """Small HTML-to-text converter which keeps visible text and spacing."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        if data:
            self.parts.append(data)

    def handle_entityref(self, name: str) -> None:  # pragma: no cover - parser handles most refs
        self.parts.append(html.unescape(f"&{name};"))

    def handle_charref(self, name: str) -> None:  # pragma: no cover - parser handles most refs
        self.parts.append(html.unescape(f"&#{name};"))


class _ListItemExtractor(HTMLParser):
    """Extract top-level <li> text from a Marker ListGroup HTML fragment."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.items: list[str] = []
        self._depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag == "li":
            if self._depth == 0:
                self._parts = []
            self._depth += 1
        elif self._depth and tag in {"br", "p", "div"}:
            self._parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "li" and self._depth:
            self._depth -= 1
            if self._depth == 0:
                value = " ".join(" ".join(self._parts).split())
                if value:
                    self.items.append(value)
                self._parts = []
        elif self._depth and tag in {"p", "div"}:
            self._parts.append(" ")

    def handle_data(self, data: str) -> None:
        if self._depth and data:
            self._parts.append(data)


def _extract_list_group_items(value: str) -> list[str]:
    """Return visible text for each top-level <li> in ListGroup.html."""
    parser = _ListItemExtractor()
    try:
        parser.feed(value or "")
        parser.close()
    except Exception:
        return []
    return parser.items


def _html_to_text(value: str) -> str:
    parser = _TextExtractor()
    try:
        parser.feed(value or "")
        parser.close()
    except Exception:
        # The fallback is deliberately conservative; it removes tags but keeps
        # their visible contents rather than trying to repair malformed HTML.
        return html.unescape(_HTML_TAG_RE.sub(" ", value or ""))
    return " ".join(" ".join(parser.parts).split())


def _markdown_to_text(value: str) -> str:
    """Strip Markdown presentation while keeping the visible words."""
    text = value or ""
    text = _MD_IMAGE_RE.sub(lambda m: " " + (m.group(1) or "") + " ", text)
    text = _MD_LINK_RE.sub(r"\1", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _MD_REF_ESCAPED_RE.sub(r"\1", text)
    text = text.replace("\\_", "_").replace("\\*", "*")
    text = _MD_EMPHASIS_RE.sub("", text)
    text = text.replace("$", " ")
    text = text.replace("\\leq", "leq").replace("\\geq", "geq")
    text = html.unescape(text)
    # Remove Markdown table separator rows; they add no source content.
    kept: list[str] = []
    for line in text.splitlines():
        if re.fullmatch(r"\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*", line):
            continue
        kept.append(line)
    return " ".join(" ".join(kept).split())


def _tokens(value: str, *, is_html: bool = False) -> list[str]:
    plain = _html_to_text(value) if is_html else _markdown_to_text(value)
    return [token.casefold() for token in _TOKEN_RE.findall(plain)]


def _similarity(left: Sequence[str], right: Sequence[str]) -> float:
    """Similarity score resilient to Markdown/HTML formatting differences."""
    if not left or not right:
        return 0.0
    left_counter = Counter(left)
    right_counter = Counter(right)
    overlap = sum((left_counter & right_counter).values())
    precision = overlap / max(1, sum(left_counter.values()))
    recall = overlap / max(1, sum(right_counter.values()))
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    seq = difflib.SequenceMatcher(None, " ".join(left), " ".join(right), autojunk=False).ratio()
    # F1 handles punctuation/formatting variations; sequence ratio keeps block
    # boundaries meaningful when several neighbouring blocks share vocabulary.
    return max(f1, seq * 0.92)


@dataclass
class MarkdownUnit:
    text: str
    original_index: int
    matched_node_id: str | None = None
    matched_node_ids: list[str] | None = None
    matched_block_type: str | None = None
    bbox: list[float] | None = None
    match_score: float | None = None
    layout_class: str | None = None


@dataclass
class JsonDescriptor:
    node_id: str
    block_type: str
    bbox: list[float] | None
    html_text: str
    tokens: list[str]
    image: bool = False
    parent_type: str | None = None
    anchor_id: str | None = None
    list_group_id: str | None = None
    list_item_index: int | None = None
    synthetic: bool = False


def _split_markdown_pages(markdown: str) -> tuple[str, list[tuple[int, str, str]]]:
    """Return prefix and [(page_index, marker, body), ...]."""
    matches = list(_PAGE_MARKER_RE.finditer(markdown))
    if not matches:
        return "", [(0, "", markdown)]
    prefix = markdown[: matches[0].start()]
    pages: list[tuple[int, str, str]] = []
    for index, match in enumerate(matches):
        body_start = match.end()
        body_end = matches[index + 1].start() if index + 1 < len(matches) else len(markdown)
        pages.append((int(match.group("page")), match.group(1).strip(), markdown[body_start:body_end]))
    return prefix, pages


def _is_bullet_start(line: str) -> bool:
    return bool(_LIST_PREFIX_RE.match(line))


def _normalize_redundant_list_prefix(line: str) -> str:
    """Удалить дублирующиеся префиксы списков в Markdown/OCR-тексте.

    Примеры:
        '- • Item' -> '- Item'
        '1. 1. Item' -> '1. Item'
        '1. 5. Item' -> '5. Item'

    Выполняет нормализацию только тех строк, в которых присутствуют два идущих подряд префикса списка.
    """

    # 1. Дублированный маркер списка: маркер Markdown + глиф маркера из системы OCR.
    bullet_match = re.match(
        r"^(?P<indent>\s{0,3})(?P<marker>[-+*])\s+"
        r"[•‣◦▪⁃]\s+(?P<text>\S.*)$",
        line,
    )

    if bullet_match:
        return (
            f"{bullet_match.group('indent')}"
            f"{bullet_match.group('marker')} "
            f"{bullet_match.group('text')}"
        )

    # 2. Повторяющийся префикс в нумерованном списке.
    # Оставляем второй номер, поскольку он соответствует фактическому содержимому PDF-файла.
    ordered_match = re.match(
        r"^(?P<indent>\s{0,3})"
        r"\d{1,3}[.)]\s+"
        r"(?P<number>\d{1,3}[.)])\s+"
        r"(?P<text>\S.*)$",
        line,
    )

    if ordered_match:
        return (
            f"{ordered_match.group('indent')}"
            f"{ordered_match.group('number')} "
            f"{ordered_match.group('text')}"
        )

    return line


def _split_markdown_units(body: str) -> list[MarkdownUnit]:
    """Split a page into paragraphs, headings, images, tables and list items."""
    lines = body.splitlines()
    raw_blocks: list[str] = []
    current: list[str] = []
    current_kind: str | None = None
    in_fence = False

    def flush() -> None:
        nonlocal current, current_kind
        value = "\n".join(current).strip("\n")
        if value.strip():
            raw_blocks.append(value)
        current = []
        current_kind = None

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            if not current:
                current_kind = "fence"
            current.append(line)
            in_fence = not in_fence
            continue
        if in_fence:
            current.append(line)
            continue

        # Нормализация дублирующихся префиксов списков Markdown/OCR.
        line = _normalize_redundant_list_prefix(line)
        stripped = line.strip()

        if not stripped:
            flush()
            continue

        is_image = bool(_IMAGE_RE.search(stripped)) and not stripped.startswith("<")
        is_bullet = _is_bullet_start(line)
        is_heading = bool(re.match(r"^\s{0,3}#{1,6}\s+", line))
        is_table = stripped.startswith("|")

        if is_image:
            flush()
            raw_blocks.append(line.strip())
            continue

        if is_bullet and current:
            flush()
        elif is_heading and current:
            flush()
        elif is_table and current and current_kind not in ("table",):
            flush()

        if not current:
            current_kind = "list" if is_bullet else "heading" if is_heading else "table" if is_table else "text"
        current.append(line)
    flush()

    return [MarkdownUnit(text=block, original_index=i) for i, block in enumerate(raw_blocks)]


def _collect_descriptors(page_node: Mapping[str, Any], page_index: int) -> list[JsonDescriptor]:
    """Collect matchable JSON blocks, including ListItems stored inside ListGroup.html.

    Marker may represent a list in either of two ways:
    - individual ListItem child nodes;
    - a ListGroup whose HTML contains <li> elements and whose children are empty.

    The second form is converted into virtual ListItem descriptors. These virtual
    descriptors intentionally have no bbox: only the enclosing ListGroup has
    geometry, so individual item coordinates must not be fabricated.
    """
    descriptors: list[JsonDescriptor] = []
    skip_types = {"Page", "PageHeader"}
    group_types = {
        "TableGroup",
        "FigureGroup",
        "ListGroup",
        "PictureGroup",
        "DiagramGroup",
    }
    image_block_types = {"Figure", "Diagram", "Picture"}

    def contains_list_item(node: Mapping[str, Any]) -> bool:
        for child in node.get("children") or []:
            if not isinstance(child, Mapping):
                continue
            if str(child.get("block_type") or "") == "ListItem":
                return True
            if contains_list_item(child):
                return True
        return False

    def visit(
        node: Mapping[str, Any],
        parent_type: str | None = None,
        parent_group_id: str | None = None,
    ) -> None:
        block_type = str(node.get("block_type") or "")
        node_id = str(node.get("id") or "")
        node_html = str(node.get("html") or "")
        bbox_raw = node.get("bbox")
        bbox = (
            [float(x) for x in bbox_raw]
            if isinstance(bbox_raw, (list, tuple)) and len(bbox_raw) == 4
            else None
        )

        current_parent = block_type if block_type in group_types else parent_type
        current_group_id = node_id if block_type == "ListGroup" else parent_group_id

        if block_type in skip_types:
            for child in node.get("children") or []:
                if isinstance(child, Mapping):
                    visit(child, current_parent, current_group_id)
            return

        if block_type in group_types:
            # Some Marker versions put every list entry in ListGroup.html and
            # leave children empty. Build virtual entries only when real
            # ListItem nodes are not present, avoiding duplicate descriptors.
            if block_type == "ListGroup" and not contains_list_item(node):
                list_items = _extract_list_group_items(node_html)
                for item_index, item_text in enumerate(list_items):
                    descriptors.append(JsonDescriptor(
                        node_id=f"{node_id}#virtual-list-item-{item_index + 1}",
                        block_type="ListItem",
                        bbox=None,
                        html_text=item_text,
                        tokens=_tokens(item_text, is_html=False),
                        image=False,
                        parent_type="ListGroup",
                        list_group_id=node_id,
                        list_item_index=item_index,
                        synthetic=True,
                    ))

            for child in node.get("children") or []:
                if isinstance(child, Mapping):
                    visit(child, current_parent, current_group_id)
            return

        image_data = node.get("images")
        is_image = block_type in image_block_types and bool(image_data)
        visible_text = _html_to_text(node_html)
        anchor_match = re.search(r"\bid\s*=\s*['\"]([^'\"]+)['\"]", node_html, flags=re.I)
        anchor_id = anchor_match.group(1) if anchor_match else None
        if not visible_text and not is_image and not anchor_id:
            # Empty Marker section headers/captions are not matchable.
            for child in node.get("children") or []:
                if isinstance(child, Mapping):
                    visit(child, block_type, current_group_id)
            return

        descriptors.append(JsonDescriptor(
            node_id=node_id,
            block_type=block_type,
            bbox=bbox,
            html_text=visible_text,
            tokens=_tokens(visible_text, is_html=False),
            image=is_image,
            parent_type=current_parent,
            anchor_id=anchor_id,
            list_group_id=current_group_id if block_type == "ListItem" else None,
            synthetic=False,
        ))
        for child in node.get("children") or []:
            if isinstance(child, Mapping):
                visit(child, block_type, current_group_id)

    for child in page_node.get("children") or []:
        if isinstance(child, Mapping):
            visit(child)
    return descriptors


def _match_units(units: list[MarkdownUnit], descriptors: list[JsonDescriptor], min_score: float) -> dict[str, Any]:
    image_desc = [d for d in descriptors if d.image]
    list_desc = [d for d in descriptors if d.block_type.casefold() == "listitem" and d.tokens]
    text_desc = [
        d for d in descriptors
        if not d.image and d.tokens and d.block_type.casefold() != "listitem"
    ]
    anchor_desc = [d for d in descriptors if d.anchor_id]
    assigned_units: set[int] = set()
    assigned_descriptors: set[int] = set()
    pairs: list[tuple[float, int, int]] = []
    composite_matches = 0
    anchor_matches = 0
    list_item_matches = 0

    # First bind standalone HTML anchors to their corresponding Marker Reference
    # node. These are real structural elements, often placed between a caption
    # and a table, and must not drift to the end of the page as unmatched text.
    for unit_index, unit in enumerate(units):
        anchor_match = re.search(r"\bid\s*=\s*['\"]([^'\"]+)['\"]", unit.text, flags=re.I)
        if not anchor_match:
            continue
        wanted_id = anchor_match.group(1)
        descriptor = next((d for d in anchor_desc if d.anchor_id == wanted_id), None)
        if descriptor:
            unit.matched_node_id = descriptor.node_id
            unit.matched_node_ids = [descriptor.node_id]
            unit.matched_block_type = descriptor.block_type
            unit.bbox = descriptor.bbox
            unit.match_score = 1.0
            assigned_units.add(unit_index)
            try:
                assigned_descriptors.add(text_desc.index(descriptor))
            except ValueError:
                pass
            anchor_matches += 1

    # Match Marker-rendered and pdf_extractor-recovered image files.
    # Ambiguous cases remain unmatched: the page-level safety guard below
    # preserves source order rather than guessing an image position.
    image_matches = 0
    assigned_image_node_ids: set[str] = set()

    for unit_index, unit in enumerate(units):
        if unit_index in assigned_units:
            continue

        image_match = _IMAGE_RE.search(unit.text)
        if not image_match:
            continue

        image_path = image_match.group("path").strip().strip("<>")
        descriptor = None

        # 1. Marker-generated image names encode block kind and ID.
        marker_match = _MARKER_IMAGE_FILE_RE.search(image_path)
        if marker_match:
            expected_page_index = int(marker_match.group("page"))
            expected_kind = marker_match.group("kind").casefold()
            expected_block = int(marker_match.group("block"))
            expected_id = (
                f"/page/{expected_page_index}/"
                f"{expected_kind}/{expected_block}"
            )

            candidates = [
                d for d in image_desc
                if d.node_id.casefold() == expected_id.casefold()
                and d.node_id not in assigned_image_node_ids
            ]

            if len(candidates) == 1:
                descriptor = candidates[0]

        # 2. Recovered image names encode PDF page and image index, but not
        #    the Marker node ID. Match only if one Picture is available there.
        if descriptor is None:
            recovered_match = _RECOVERED_IMAGE_RE.search(image_path)
            if recovered_match:
                expected_page_index = int(recovered_match.group("page")) - 1
                page_prefix = f"/page/{expected_page_index}/"

                candidates = [
                    d for d in image_desc
                    if d.block_type.casefold() == "picture"
                    and d.node_id.startswith(page_prefix)
                    and d.node_id not in assigned_image_node_ids
                ]

                if len(candidates) == 1:
                    descriptor = candidates[0]

        if descriptor is None:
            continue

        unit.matched_node_id = descriptor.node_id
        unit.matched_node_ids = [descriptor.node_id]
        unit.matched_block_type = descriptor.block_type
        unit.bbox = descriptor.bbox
        unit.match_score = 1.0

        assigned_units.add(unit_index)
        assigned_image_node_ids.add(descriptor.node_id)
        image_matches += 1

    # Match Markdown list units to ListItem descriptors in document order.
    # Marker can provide real ListItem nodes or virtual entries extracted from
    # ListGroup.html. Monotonic sequence alignment avoids crossing list items
    # when several groups occur on the same page.
    list_unit_indices = [
        index
        for index, unit in enumerate(units)
        if unit.text.splitlines()
        and _is_bullet_start(next((line for line in unit.text.splitlines() if line.strip()), ""))
        and index not in assigned_units
    ]
    list_matching_threshold = max(min_score, 0.65)
    if list_unit_indices and list_desc:
        row_count = len(list_unit_indices)
        col_count = len(list_desc)
        scores = [
            [
                _similarity(_tokens(units[unit_index].text), descriptor.tokens)
                for descriptor in list_desc
            ]
            for unit_index in list_unit_indices
        ]
        # dp[i][j] is the best total match score using the first i Markdown
        # list units and first j JSON list items. Skipping either side is allowed.
        dp = [[0.0] * (col_count + 1) for _ in range(row_count + 1)]
        choice = [[None] * (col_count + 1) for _ in range(row_count + 1)]
        for i in range(1, row_count + 1):
            for j in range(1, col_count + 1):
                best = dp[i - 1][j]
                selected = "skip_unit"
                if dp[i][j - 1] > best:
                    best = dp[i][j - 1]
                    selected = "skip_descriptor"
                score = scores[i - 1][j - 1]
                match_total = dp[i - 1][j - 1] + score
                if score >= list_matching_threshold and match_total >= best:
                    best = match_total
                    selected = "match"
                dp[i][j] = best
                choice[i][j] = selected

        matched_pairs: list[tuple[int, int, float]] = []
        i, j = row_count, col_count
        while i > 0 and j > 0:
            selected = choice[i][j]
            if selected == "match":
                matched_pairs.append((list_unit_indices[i - 1], j - 1, scores[i - 1][j - 1]))
                i -= 1
                j -= 1
            elif selected == "skip_unit":
                i -= 1
            elif selected == "skip_descriptor":
                j -= 1
            else:
                break

        for unit_index, descriptor_index, score in reversed(matched_pairs):
            unit = units[unit_index]
            descriptor = list_desc[descriptor_index]
            unit.matched_node_id = descriptor.node_id
            unit.matched_node_ids = [descriptor.node_id]
            unit.matched_block_type = "ListItem"
            # Virtual items intentionally have no individual bbox. Do not copy
            # the enclosing ListGroup bbox onto every child item.
            unit.bbox = descriptor.bbox
            unit.match_score = round(score, 4)
            assigned_units.add(unit_index)
            list_item_matches += 1

    # Detect a single Markdown paragraph assembled from adjacent Marker text
    # blocks (for example, the end of a left column followed by the start of
    # the right column). When multiple JSON blocks occur as near-exact,
    # non-overlapping substrings and collectively cover the paragraph, bind
    # the Markdown unit to all of them. Its reading-order anchor is the first
    # textual part, not whichever partial block happens to score highest.
    for unit_index, unit in enumerate(units):
        if unit_index in assigned_units or _IMAGE_RE.search(unit.text):
            continue
        unit_tokens = _tokens(unit.text)
        if len(unit_tokens) < 20:
            continue
        spans: list[tuple[int, int, int, float]] = []
        for desc_index, descriptor in enumerate(text_desc):
            if desc_index in assigned_descriptors or len(descriptor.tokens) < 8:
                continue
            matcher = difflib.SequenceMatcher(None, descriptor.tokens, unit_tokens, autojunk=False)
            blocks = [b for b in matcher.get_matching_blocks() if b.size >= max(8, int(len(descriptor.tokens) * 0.68))]
            if not blocks:
                continue
            best = max(blocks, key=lambda b: b.size)
            coverage = best.size / max(1, len(descriptor.tokens))
            if coverage >= 0.78:
                spans.append((best.b, best.b + best.size, desc_index, coverage))
        spans.sort(key=lambda item: (item[0], item[1]))
        non_overlapping: list[tuple[int, int, int, float]] = []
        last_end = -1
        for span in spans:
            if span[0] >= last_end:
                non_overlapping.append(span)
                last_end = span[1]
        if len(non_overlapping) < 2:
            continue
        covered_tokens = sum(end - start for start, end, _, _ in non_overlapping)
        if covered_tokens / len(unit_tokens) < 0.78:
            continue
        chosen = [text_desc[desc_index] for _, _, desc_index, _ in non_overlapping]
        first = chosen[0]
        unit.matched_node_id = first.node_id
        unit.matched_node_ids = [descriptor.node_id for descriptor in chosen]
        unit.matched_block_type = "CompositeText"
        unit.bbox = first.bbox
        unit.match_score = round(covered_tokens / len(unit_tokens), 4)
        for _, _, desc_index, _ in non_overlapping:
            assigned_descriptors.add(desc_index)
        assigned_units.add(unit_index)
        composite_matches += 1

    for unit_index, unit in enumerate(units):
        if unit_index in assigned_units:
            continue
        if _IMAGE_RE.search(unit.text):
            continue
        unit_tokens = _tokens(unit.text)
        if not unit_tokens:
            continue
        for desc_index, descriptor in enumerate(text_desc):
            if desc_index in assigned_descriptors:
                continue
            score = _similarity(unit_tokens, descriptor.tokens)
            if score >= min_score:
                pairs.append((score, unit_index, desc_index))

    # Global best-first assignment prevents an early generic block from
    # consuming a descriptor which is a much better match for a later block.
    pairs.sort(reverse=True)
    for score, unit_index, desc_index in pairs:
        if unit_index in assigned_units or desc_index in assigned_descriptors:
            continue
        unit = units[unit_index]
        descriptor = text_desc[desc_index]
        unit.matched_node_id = descriptor.node_id
        unit.matched_node_ids = [descriptor.node_id]
        unit.matched_block_type = descriptor.block_type
        unit.bbox = descriptor.bbox
        unit.match_score = round(score, 4)
        assigned_units.add(unit_index)
        assigned_descriptors.add(desc_index)

    return {
        "matched_units": len(assigned_units),
        "text_matches": len(assigned_units) - image_matches,
        "image_matches": image_matches,
        "anchor_matches": anchor_matches,
        "composite_matches": composite_matches,
        "list_matching": {
            "markdown_list_units": len(list_unit_indices),
            "json_list_items": len(list_desc),
            "matched_list_items": list_item_matches,
            "unmatched_list_units": sum(
                1 for index in list_unit_indices if units[index].matched_node_id is None
            ),
            "virtual_list_items": sum(1 for descriptor in list_desc if descriptor.synthetic),
            "real_list_item_nodes": sum(1 for descriptor in list_desc if not descriptor.synthetic),
            "match_threshold": list_matching_threshold,
        },
        "unmatched_units": [
            {"index": unit.original_index, "preview": unit.text[:180]}
            for unit in units if unit.matched_node_id is None
        ],
    }


def _bbox_width(bbox: Sequence[float] | None) -> float:
    return max(0.0, float(bbox[2]) - float(bbox[0])) if bbox else 0.0


def _reading_order(
    units: list[MarkdownUnit],
    page_node: Mapping[str, Any],
    descriptors: Sequence[JsonDescriptor],
    *,
    wide_width_ratio: float,
) -> tuple[list[MarkdownUnit], str]:
    """Order wide blocks, then left and right columns, top-to-bottom.

    A small prelude handles short title labels (for example "Research Article")
    directly above a wide title. Centered table captions are treated as part of
    the full-width table band even when the caption text itself is short.
    """
    page_bbox = page_node.get("bbox") or [0, 0, 601, 801]
    page_width = max(1.0, float(page_bbox[2]) - float(page_bbox[0]))
    page_mid = float(page_bbox[0]) + page_width / 2.0

    mapped = [u for u in units if u.bbox]
    if not mapped:
        return units, "original_no_geometry_matches"

    wide: list[MarkdownUnit] = []
    narrow: list[MarkdownUnit] = []
    for unit in units:
        if not unit.bbox:
            narrow.append(unit)
            continue
        width = _bbox_width(unit.bbox)
        center_x = (unit.bbox[0] + unit.bbox[2]) / 2.0
        centered_caption = (
            unit.matched_block_type == "Caption"
            and abs(center_x - page_mid) <= page_width * 0.08
            and width >= page_width * 0.18
        )
        if width >= page_width * wide_width_ratio or centered_caption:
            unit.layout_class = "wide"
            wide.append(unit)
        else:
            unit.layout_class = "left" if center_x < page_mid else "right"
            narrow.append(unit)

    key_y = lambda u: (float(u.bbox[1]) if u.bbox else float("inf"), float(u.bbox[0]) if u.bbox else float("inf"), u.original_index)
    if wide:
        min_wide_top = min(float(u.bbox[1]) for u in wide if u.bbox)
        max_wide_bottom = max(float(u.bbox[3]) for u in wide if u.bbox)
        # Narrow blocks located above the end of the wide band belong to
        # front matter (e.g. centered affiliations and metadata on page 1),
        # not to the two-column body. Sort them together with wide blocks.
        front_matter = [
            u for u in narrow
            if u.bbox and float(u.bbox[1]) < max_wide_bottom
        ]
        late_narrow = [u for u in narrow if u not in front_matter]
        min_late_top = min((float(u.bbox[1]) for u in late_narrow if u.bbox), default=float("inf"))
        top_band = not late_narrow or max_wide_bottom <= min_late_top + 24.0
        if top_band:
            front_band_sorted = sorted(front_matter + wide, key=key_y)
            left_sorted = sorted([u for u in late_narrow if u.layout_class == "left"], key=key_y)
            right_sorted = sorted([u for u in late_narrow if u.layout_class == "right"], key=key_y)
            unmatched = sorted([u for u in units if not u.bbox], key=lambda u: u.original_index)
            return front_band_sorted + left_sorted + right_sorted + unmatched, "front_matter_wide_band_then_left_then_right"

    if not wide:
        left_sorted = sorted([u for u in units if u.layout_class == "left"], key=key_y)
        right_sorted = sorted([u for u in units if u.layout_class == "right"], key=key_y)
        unmatched = sorted([u for u in units if not u.bbox], key=lambda u: u.original_index)
        if left_sorted and right_sorted:
            return left_sorted + right_sorted + unmatched, "two_columns_left_then_right"
        return sorted(units, key=key_y), "single_column_top_to_bottom"

    # Mixed/overlapping layout: keep global vertical order; x breaks ties.
    return sorted(units, key=key_y), "overlapping_layout_top_to_bottom"


def _strip_list_prefix(value: str) -> str:
    lines = value.splitlines()
    if lines:
        lines[0] = _LIST_PREFIX_RE.sub("", lines[0], count=1)
    return "\n".join(lines).strip()


def _split_references(value: str, *, preserve_prefix: bool = True) -> list[str]:
    """Split a references section into one Markdown list item per [n] record."""
    text = " ".join(value.split())
    if not text:
        return []
    matches = list(_REFERENCE_RE.finditer(text))
    if len(matches) < 2:
        return ["- " + text] if text else []

    prefix = text[: matches[0].start()].strip()
    # Retain page anchors (e.g. <span id="page-8-0"></span>) before the first
    # reference. Other pre-reference text is retained too; it is not guessed away.
    prefix = prefix if preserve_prefix else ""
    entries: list[str] = []
    for index, match in enumerate(matches):
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        entry = text[start:end].strip()
        if index == 0 and prefix:
            entry = prefix + " " + entry
        if entry:
            entries.append("- " + entry)
    return entries


def _split_backmatter(
    units: list[MarkdownUnit],
    page_index: int,
    *,
    references_started: bool = False,
) -> tuple[list[MarkdownUnit], dict[str, Any]]:
    """Separate merged back-matter headings and bibliography entries.

    Detection is content-based rather than tied to a fixed page number, so the
    same handling works when another article has a different page count or the
    References section begins earlier/later.
    """
    combined_index = next(
        (i for i, unit in enumerate(units) if _BACKMATTER_HEADING_RE.search(unit.text)),
        None,
    )
    if combined_index is not None:
        combined = _strip_list_prefix(units[combined_index].text)
        matches = list(_BACKMATTER_HEADING_RE.finditer(combined))
        rebuilt: list[MarkdownUnit] = units[:combined_index]
        reference_text = ""
        references_detected = False
        for idx, match in enumerate(matches):
            heading = re.sub(r"\s+", " ", match.group("heading")).strip()
            start = match.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(combined)
            body = combined[start:end].strip()
            # These are section headings in the PDF, not new content.
            rebuilt.append(MarkdownUnit(text=f"### {heading}", original_index=units[combined_index].original_index))
            if heading.casefold().endswith("conclusions") or heading.casefold() != "references":
                if body:
                    rebuilt.append(MarkdownUnit(text=body, original_index=units[combined_index].original_index))
            else:
                references_detected = True
                reference_text = body
                # Include any following Markdown list items/continuation lines
                # from this page; they belong to the same References section.
                for extra in units[combined_index + 1:]:
                    extra_text = _strip_list_prefix(extra.text)
                    if extra_text:
                        reference_text += " " + extra_text
                break
        if references_detected and reference_text:
            refs = _split_references(reference_text)
            for ref in refs:
                rebuilt.append(MarkdownUnit(text=ref, original_index=units[combined_index].original_index))
            return rebuilt, {
                "headings_split": len(matches),
                "references_split": len(refs),
                "backmatter_detected": True,
                "references_started": True,
            }
        # If the References heading was a standalone block with no text after it,
        # retain following blocks; a later page may continue the bibliography.
        rebuilt.extend(units[combined_index + 1:])
        return rebuilt, {
            "headings_split": len(matches),
            "references_split": 0,
            "backmatter_detected": True,
            "references_started": references_started or any(
                m.group("heading").casefold() == "references" for m in matches
            ),
        }

    # On subsequent pages, numbered bibliography items may continue without a
    # repeated References heading. Only split when the previous page established
    # that the bibliography has started and this page begins with [n].
    if references_started and units:
        first_text = _strip_list_prefix(units[0].text)
        if _REFERENCE_PAGE_START_RE.match(first_text):
            combined_parts = [_strip_list_prefix(unit.text) for unit in units if unit.text.strip()]
            combined = " ".join(part for part in combined_parts if part)
            refs = _split_references(combined)
            if refs:
                rebuilt = [MarkdownUnit(text=ref, original_index=i) for i, ref in enumerate(refs)]
                return rebuilt, {
                    "headings_split": 0,
                    "references_split": len(refs),
                    "backmatter_detected": True,
                    "references_started": True,
                }

    return units, {
        "headings_split": 0,
        "references_split": 0,
        "backmatter_detected": False,
        "references_started": references_started,
    }


def _render_page(marker: str, units: Sequence[MarkdownUnit]) -> str:
    body = "\n\n".join(unit.text.strip() for unit in units if unit.text.strip())
    if marker:
        return marker + ("\n\n" + body if body else "")
    return body


def _safe_asset_path(name: str) -> Path:
    """Return a safe relative asset path; reject traversal and absolute paths."""
    normalized = str(name).replace("\\", "/")
    pure = Path(normalized)
    if pure.is_absolute() or re.match(r"^[A-Za-z]:", normalized):
        raise ValueError(f"Asset path must be relative: {name!r}")
    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        raise ValueError(f"Unsafe asset path: {name!r}")
    return Path(*parts)


def _load_markdown_input(
    markdown_text: str | Path | None,
    markdown_path: str | Path | None,
) -> tuple[str, str | None]:
    """Load Markdown from memory, or from a legacy path argument."""
    if markdown_text is not None:
        if isinstance(markdown_text, Path):
            path = markdown_text.expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Markdown file not found: {path}")
            return path.read_text(encoding="utf-8-sig"), path.name
        if not isinstance(markdown_text, str):
            raise TypeError("markdown_text must be str or pathlib.Path")
        # Backward compatibility: a single-line positional string that names
        # an existing file is interpreted as a path. Multiline strings are text.
        if len(markdown_text) < 4096 and "\n" not in markdown_text and "\r" not in markdown_text:
            try:
                candidate = Path(markdown_text).expanduser()
                if candidate.is_file():
                    path = candidate.resolve()
                    return path.read_text(encoding="utf-8-sig"), path.name
            except OSError:
                pass
        return markdown_text, None

    if markdown_path is not None:
        path = Path(markdown_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Markdown file not found: {path}")
        return path.read_text(encoding="utf-8-sig"), path.name

    raise ValueError("Pass markdown_text or markdown_path")


def _load_json_input(
    merged_json_data: Mapping[str, Any] | str | bytes | bytearray | Path | None,
    merged_json_path: str | Path | None,
) -> tuple[dict[str, Any], str | None]:
    """Load merged JSON from memory, JSON text/bytes, or a legacy file path."""
    value: Any = merged_json_data
    source_name: str | None = None

    if value is None and merged_json_path is not None:
        path = Path(merged_json_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Merged JSON file not found: {path}")
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        source_name = path.name

    elif isinstance(value, Path):
        path = value.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Merged JSON file not found: {path}")
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        source_name = path.name

    elif isinstance(value, (bytes, bytearray)):
        value = json.loads(bytes(value).decode("utf-8-sig"))

    elif isinstance(value, str):
        # Backward compatibility for positional path input.
        stripped = value.lstrip()
        is_json_text = stripped.startswith("{") or stripped.startswith("[")
        if not is_json_text and len(value) < 4096 and "\n" not in value and "\r" not in value:
            try:
                candidate = Path(value).expanduser()
                if candidate.is_file():
                    path = candidate.resolve()
                    value = json.loads(path.read_text(encoding="utf-8-sig"))
                    source_name = path.name
                else:
                    value = json.loads(value)
            except OSError:
                value = json.loads(value)
        else:
            value = json.loads(value)

    if not isinstance(value, Mapping):
        raise TypeError("merged_json_data must be a JSON object or path to one")

    return dict(value), source_name


def postprocess_markdown(
    markdown_text: str | Path | None = None,
    merged_json_data: Mapping[str, Any] | str | bytes | bytearray | Path | None = None,
    *,
    assets: Mapping[str, bytes] | None = None,
    source_name: str | None = None,
    output: bool = False,
    output_dir: str | Path | None = None,
    markdown_path: str | Path | None = None,
    merged_json_path: str | Path | None = None,
    output_path: str | Path | None = None,
    report_path: str | Path | None = None,
    save_assets: bool = True,
    min_match_score: float = 0.48,
    wide_width_ratio: float = 0.55,
    reorder_pages: bool = True,
    split_backmatter: bool = True,
) -> dict[str, Any]:
    """Postprocess Markdown using Marker geometry, in memory by default.

    Preferred pipeline use::

        result = postprocess_markdown(
            extracted["markdown_text"],
            extracted["merged_json_data"],
            assets=extracted["assets"],
            source_name="book.pdf",
            output=False,
        )

    Args:
        markdown_text: Markdown string from ``extract_pdf``. A Path is accepted
            for convenience, but passing a string path should use markdown_path.
        merged_json_data: Merged Marker JSON dictionary from ``extract_pdf``.
            JSON text/bytes and Path are also accepted.
        assets: In-memory image assets from ``extract_pdf`` (relative path -> bytes).
        source_name: Original PDF filename, used for output naming and diagnostics.
        output: If False (default), create no files or directories. If True,
            save processed Markdown, diagnostics JSON and, by default, image assets.
        output_dir: Required when output=True.
        markdown_path / merged_json_path: Backward-compatible file input arguments.
        output_path / report_path: Optional explicit output filenames; only valid
            with output=True.
        save_assets: Persist supplied assets when output=True.
        min_match_score: Minimum text-match score (0..1).
        wide_width_ratio: Fraction of page width used to classify full-width blocks.
        reorder_pages: Apply geometry-based ordering where safe.
        split_backmatter: Split recognized end sections and references.

    Returns:
        ``markdown_text``, ``merged_json_data``, ``assets``, ``report``,
        ``changed`` and optional output paths. No input object is mutated.
    """
    if not 0.0 <= min_match_score <= 1.0:
        raise ValueError("min_match_score must be between 0 and 1")
    if not 0.3 <= wide_width_ratio <= 0.9:
        raise ValueError("wide_width_ratio must be between 0.3 and 0.9")

    if not output and (output_path is not None or report_path is not None):
        raise ValueError(
            "output_path/report_path require output=True. "
            "output_dir may be supplied in memory mode but will not be created or used."
        )
    if output and output_dir is None:
        raise ValueError("output_dir is required when output=True")

    markdown, markdown_input_name = _load_markdown_input(
        markdown_text,
        markdown_path,
    )
    merged, json_input_name = _load_json_input(
        merged_json_data,
        merged_json_path,
    )

    json_pages = merged.get("children")
    if not isinstance(json_pages, list):
        raise ValueError(
            "Merged JSON must contain a top-level 'children' array of page nodes"
        )

    asset_data: dict[str, bytes] = {}
    for name, data in (assets or {}).items():
        safe_name = _safe_asset_path(str(name)).as_posix()
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError(f"Asset {name!r} must contain bytes")
        asset_data[safe_name] = bytes(data)

    prefix, pages = _split_markdown_pages(markdown)
    output_pages: list[str] = []
    page_reports: list[dict[str, Any]] = []
    references_started = False

    for page_index, marker, body in pages:
        units = _split_markdown_units(body)
        original_units = list(units)
        json_page = (
            json_pages[page_index]
            if 0 <= page_index < len(json_pages)
            else None
        )

        if json_page is None:
            page_reports.append({
                "page": page_index,
                "status": "no_matching_json_page",
                "units": len(units),
                "matched_units": 0,
                "unmatched_images": [],
                "order_mode": "preserved_no_json_page",
            })
            output_pages.append(_render_page(marker, units))
            continue

        backmatter_info = {
            "headings_split": 0,
            "references_split": 0,
            "backmatter_detected": False,
        }

        if split_backmatter:
            units, backmatter_info = _split_backmatter(
                units,
                page_index,
                references_started=references_started,
            )
            references_started = bool(
                backmatter_info.get("references_started", references_started)
            )

        descriptors = _collect_descriptors(json_page, page_index)

        # Detect ListGroup anywhere in the page tree, not only as a direct child.
        def contains_block_type(node: Mapping[str, Any], wanted: str) -> bool:
            if str(node.get("block_type") or "") == wanted:
                return True
            return any(
                contains_block_type(child, wanted)
                for child in (node.get("children") or [])
                if isinstance(child, Mapping)
            )

        has_list_group = contains_block_type(json_page, "ListGroup")

        if not backmatter_info["backmatter_detected"]:
            match_report = _match_units(
                units,
                descriptors,
                min_match_score,
            )
        else:
            match_report = {
                "matched_units": 0,
                "text_matches": 0,
                "image_matches": 0,
                "list_matching": {
                    "markdown_list_units": 0,
                    "json_list_items": 0,
                    "matched_list_items": 0,
                    "unmatched_list_units": 0,
                    "virtual_list_items": 0,
                    "real_list_item_nodes": 0,
                    "match_threshold": max(min_match_score, 0.65),
                },
                "unmatched_units": [],
            }

        # A visual unit without a verified JSON bbox must not be moved.
        unmatched_images = [
            unit for unit in units
            if _IMAGE_RE.search(unit.text)
            and (unit.matched_node_id is None or unit.bbox is None)
        ]

        if (
            reorder_pages
            and not has_list_group
            and not backmatter_info["backmatter_detected"]
        ):
            if unmatched_images:
                ordered_units = units
                order_mode = "preserved_original_due_to_unmatched_image"
            else:
                ordered_units, order_mode = _reading_order(
                    units,
                    json_page,
                    descriptors,
                    wide_width_ratio=wide_width_ratio,
                )
        else:
            ordered_units = units
            order_mode = (
                "preserved_listgroup_or_backmatter"
                if has_list_group or backmatter_info["backmatter_detected"]
                else "reordering_disabled"
            )

        output_pages.append(
            _render_page(marker, ordered_units)
        )

        page_reports.append({
            "page": page_index,
            "status": "processed",
            "units_before": len(original_units),
            "units_after": len(ordered_units),
            "json_descriptors": len(descriptors),
            "matched_units": match_report["matched_units"],
            "text_matches": match_report["text_matches"],
            "image_matches": match_report["image_matches"],
            "list_matching": match_report.get("list_matching", {}),
            "unmatched_units": match_report["unmatched_units"],
            "unmatched_images": [
                {
                    "index": unit.original_index,
                    "preview": unit.text[:180],
                }
                for unit in unmatched_images
            ],
            "order_mode": order_mode,
            "backmatter": backmatter_info,
            "original_order": [
                node_id
                for unit in units
                for node_id in (
                    unit.matched_node_ids
                    or ([unit.matched_node_id] if unit.matched_node_id else [])
                )
            ],
            "final_order": [
                node_id
                for unit in ordered_units
                for node_id in (
                    unit.matched_node_ids
                    or ([unit.matched_node_id] if unit.matched_node_id else [])
                )
            ],
        })

    result_text = (
        prefix
        + ("\n\n" if prefix and output_pages else "")
        + "\n\n".join(output_pages)
    )
    if markdown.endswith("\n") and not result_text.endswith("\n"):
        result_text += "\n"

    output_md: Path | None = None
    output_report: Path | None = None

    # Check Markdown image references against the in-memory asset dictionary.
    referenced_assets = {
        _safe_asset_path(match.group("path").strip().strip("<>" )).as_posix()
        for match in _IMAGE_RE.finditer(result_text)
        if not re.match(r"^(?:https?:|data:)", match.group("path").strip(), re.I)
    }
    missing_assets = sorted(
        path for path in referenced_assets
        if path not in asset_data and not Path(path).is_absolute()
    )

    list_matching_summary = {
        key: sum(
            int(page.get("list_matching", {}).get(key, 0))
            for page in page_reports
        )
        for key in (
            "markdown_list_units",
            "json_list_items",
            "matched_list_items",
            "unmatched_list_units",
            "virtual_list_items",
            "real_list_item_nodes",
        )
    }
    list_matching_summary["match_threshold"] = max(min_match_score, 0.65)

    report = {
        "schema_version": 2,
        "source_name": source_name or markdown_input_name or json_input_name or "document.pdf",
        "input_mode": "memory" if markdown_input_name is None and json_input_name is None else "mixed_or_path",
        "output_enabled": bool(output),
        "page_count_markdown": len(pages),
        "page_count_json": len(json_pages),
        "changed": result_text != markdown,
        "asset_count": len(asset_data),
        "referenced_asset_count": len(referenced_assets),
        "missing_assets": missing_assets,
        "list_matching": list_matching_summary,
        "settings": {
            "min_match_score": min_match_score,
            "wide_width_ratio": wide_width_ratio,
            "reorder_pages": reorder_pages,
            "split_backmatter": split_backmatter,
        },
        "pages": page_reports,
    }

    if output:
        output_root = Path(output_dir).expanduser().resolve()
        output_root.mkdir(parents=True, exist_ok=True)

        stem = Path(source_name or markdown_input_name or "document.pdf").stem
        output_md = (
            Path(output_path).expanduser().resolve()
            if output_path
            else output_root / f"{stem}.postprocessed.md"
        )
        output_report = (
            Path(report_path).expanduser().resolve()
            if report_path
            else output_root / f"{stem}.postprocess.json"
        )

        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text(
            result_text,
            encoding="utf-8",
            newline="\n",
        )

        if save_assets:
            for relative_name, data in asset_data.items():
                relative = _safe_asset_path(relative_name)
                destination = output_md.parent / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(data)

        report["markdown_output"] = str(output_md)
        report["report_output"] = str(output_report)
        report["asset_output_enabled"] = bool(save_assets)

        output_report.parent.mkdir(parents=True, exist_ok=True)
        output_report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    LOGGER.info(
        "Markdown postprocessing finished: pages=%s, changed=%s, output=%s",
        len(pages),
        report["changed"],
        str(output_md) if output_md else "<memory>",
    )

    return {
        "markdown_text": result_text,
        "merged_json_data": merged,
        "assets": asset_data,
        "markdown_path": output_md,
        "report_path": output_report,
        "changed": report["changed"],
        "output_enabled": bool(output),
        "report": report,
    }

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reorder Marker Markdown blocks using merged JSON geometry."
    )
    parser.add_argument("markdown", help="Path to Marker/extractor .md file")
    parser.add_argument("merged_json", help="Path to matching merged.json file")
    parser.add_argument(
        "--output",
        action="store_true",
        help="Persist processed Markdown, report and assets (default: memory/stdout only)",
    )
    parser.add_argument("--output-dir", help="Output directory; required with --output")
    parser.add_argument("--output-file", help="Optional output Markdown filename")
    parser.add_argument("--report", help="Optional output diagnostics JSON filename")
    parser.add_argument("--min-match-score", type=float, default=0.48)
    parser.add_argument("--wide-width-ratio", type=float, default=0.55)
    parser.add_argument("--no-reorder", action="store_true")
    parser.add_argument("--no-backmatter-split", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    if args.output and not args.output_dir:
        parser.error("--output-dir is required when --output is specified")

    result = postprocess_markdown(
        markdown_path=args.markdown,
        merged_json_path=args.merged_json,
        source_name=Path(args.markdown).name,
        output=args.output,
        output_dir=args.output_dir,
        output_path=args.output_file,
        report_path=args.report,
        min_match_score=args.min_match_score,
        wide_width_ratio=args.wide_width_ratio,
        reorder_pages=not args.no_reorder,
        split_backmatter=not args.no_backmatter_split,
    )

    if args.output:
        print(f"Markdown: {result['markdown_path']}")
        print(f"Report:   {result['report_path']}")
    else:
        print(result["markdown_text"])

    print(f"Changed:  {result['changed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


