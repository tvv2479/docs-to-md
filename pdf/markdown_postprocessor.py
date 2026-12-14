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

Типичное применение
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
_ELEMENT_ID_COMMENT_RE = re.compile(
    r"^<!--\s*element_id\s*:\s*(?P<element_id>[A-Za-z0-9_-]+)\s*-->$"
)


class _TextExtractor(HTMLParser):
    """Небольшой конвертер HTML в текст, сохраняющий видимый текст и интервалы."""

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
    """Извлекает текст верхнего уровня <li> из фрагмента HTML ListGroup."""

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
    """Возвращает видимый текст для каждого элемента <li> верхнего уровня в файле ListGroup.html."""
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
        # Этот резервный вариант намеренно сделан консервативным: он удаляет теги, 
        # но сохраняет их видимое содержимое, вместо того чтобы пытаться исправить некорректный HTML-код.
        return html.unescape(_HTML_TAG_RE.sub(" ", value or ""))
    return " ".join(" ".join(parser.parts).split())


def _markdown_to_text(value: str) -> str:
    """Удаляет разметку Markdown, сохранив при этом видимый текст."""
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
    """Показатель сходства, устойчивый к различиям в форматировании Markdown/HTML."""
    if not left or not right:
        return 0.0
    left_counter = Counter(left)
    right_counter = Counter(right)
    overlap = sum((left_counter & right_counter).values())
    precision = overlap / max(1, sum(left_counter.values()))
    recall = overlap / max(1, sum(right_counter.values()))
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    seq = difflib.SequenceMatcher(None, " ".join(left), " ".join(right), autojunk=False).ratio()
    # F1 учитывает вариации в пунктуации и форматировании; коэффициент последовательности (sequence ratio) 
    # позволяет сохранить осмысленность границ блоков в тех случаях, когда соседние блоки имеют общую лексику.
    return max(f1, seq * 0.92)


@dataclass
class MarkdownUnit:
    text: str
    original_index: int
    element_id: str | None = None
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
    """Возвращает префикс иd [(page_index, marker, body), ...]."""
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
    """Удаляет дублирующиеся префиксы списков в Markdown/OCR-тексте.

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
    """Split Markdown into units and attach element_id comments to their blocks."""
    lines = body.splitlines()
    raw_blocks: list[tuple[str, str | None]] = []
    current: list[str] = []
    current_kind: str | None = None
    current_element_id: str | None = None
    pending_element_id: str | None = None
    in_fence = False

    def flush() -> None:
        nonlocal current, current_kind, current_element_id
        value = "\n".join(current).strip("\n")
        if value.strip():
            raw_blocks.append((value, current_element_id))
        current = []
        current_kind = None
        current_element_id = None

    for line in lines:
        stripped = line.strip()

        if not in_fence:
            id_match = _ELEMENT_ID_COMMENT_RE.fullmatch(stripped)
            if id_match:
                if current:
                    flush()
                if pending_element_id is not None:
                    raise ValueError(
                        "Found consecutive element_id comments without a Markdown block: "
                        f"{pending_element_id!r}, {id_match.group('element_id')!r}"
                    )
                pending_element_id = id_match.group("element_id")
                continue

        if stripped.startswith("```") or stripped.startswith("~~~"):
            if not current:
                current_kind = "fence"
                current_element_id = pending_element_id
                pending_element_id = None
            current.append(line)
            in_fence = not in_fence
            continue
        if in_fence:
            current.append(line)
            continue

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
            raw_blocks.append((line.strip(), pending_element_id))
            pending_element_id = None
            continue

        if is_bullet and current:
            flush()
        elif is_heading and current:
            flush()
        elif is_table and current and current_kind not in ("table",):
            flush()

        if not current:
            current_kind = "list" if is_bullet else "heading" if is_heading else "table" if is_table else "text"
            current_element_id = pending_element_id
            pending_element_id = None
        current.append(line)

    flush()
    if pending_element_id is not None:
        raise ValueError(
            f"element_id comment {pending_element_id!r} is not followed by a Markdown block"
        )

    return [
        MarkdownUnit(text=block, original_index=i, element_id=element_id)
        for i, (block, element_id) in enumerate(raw_blocks)
    ]


def _collect_descriptors(page_node: Mapping[str, Any], page_index: int) -> list[JsonDescriptor]:
    """Соберает сопоставимые JSON-блоки, включая элементы списка (ListItems), содержащиеся внутри ListGroup.html. 

       Маркер может представлять список одним из двух способов:
        - в виде отдельных дочерних узлов — элементов списка (ListItem); 
        - в виде группы элементов списка (ListGroup), HTML-код которой содержит элементы `<li>`, при этом сами дочерние узлы отсутствуют. 

       Второй вариант преобразуется в виртуальные дескрипторы элементов списка (ListItem). 
       У таких виртуальных дескрипторов намеренно отсутствует ограничивающий прямоугольник (bbox): 
       геометрическими характеристиками обладает только содержащая их группа (ListGroup), 
       поэтому координаты отдельных элементов создавать искусственно не следует.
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
            # В некоторых версиях Marker каждый элемент списка помещается в ListGroup.html, 
            # при этом дочерние элементы остаются пустыми. Виртуальные элементы создаются только в том случае, 
            # если отсутствуют фактические узлы ListItem, это позволяет избежать дублирования дескрипторов.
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

    # Сначала привязывает отдельные HTML-якоря к соответствующим им узлам-ссылкам на маркеры (Marker Reference nodes). 
    # Это реальные структурные элементы, которые зачастую располагаются между подписью и таблицей, 
    # они не должны смещаться в конец страницы в качестве «бесхозного» текста.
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

    # Сопоставление файлов изображений, полученных с помощью Marker и извлеченных посредством pdf_extractor. 
    # В неоднозначных случаях сопоставление не выполняется: предусмотренный на уровне страниц защитный механизм 
    # сохраняет исходный порядок элементов, не пытаясь угадать точное расположение изображения.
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

        # 1. Имена изображений, созданные маркером, содержат информацию о типе блока и его ID.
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

        # 2. Имена изображений, извлеченные с помощью pdf_extractor, содержат информацию о странице PDF 
        # и индексе изображения, но не ID узла Marker. 
        # Сопоставление выполняется только в случае наличия одного доступного элемента Picture.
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

    # Сопоставьте элементы списка в формате Markdown с дескрипторами `ListItem` в порядке их следования в документе.
    # Маркер может предоставлять как реальные узлы `ListItem`, так и виртуальные записи, извлеченные из `ListGroup.html`. 
    # Использование монотонного выравнивания последовательностей позволяет избежать пересечения элементов списка в тех случаях, 
    # когда на одной странице присутствует несколько групп.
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
        # dp[i][j] — это наилучший суммарный показатель соответствия при использовании первых i элементов списка Markdown 
        # и первых j элементов списка JSON. Допускается пропуск элементов с любой из сторон.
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
            # Виртуальные элементы намеренно не имеют собственных ограничивающих рамок (bbox). 
            # Не следует копировать ограничивающую рамку, охватывающую ListGroup, для каждого дочернего элемента.
            unit.bbox = descriptor.bbox
            unit.match_score = round(score, 4)
            assigned_units.add(unit_index)
            list_item_matches += 1

    # Выявляет единый абзац разметки Markdown, сформированный из текста, расположенного в смежных блоках (например, 
    # в конце левого столбца и в начале правого). Если несколько JSON-блоков представлены в виде практически идентичных, 
    # неперекрывающихся подстрок, которые в совокупности образуют данный абзац, свяжите этот фрагмент Markdown со всеми указанными блоками. 
    # В качестве якоря, определяющего порядок чтения, используйте первую текстовую часть — независимо от того, какой из отдельных 
    # блоков получил более высокий показатель соответствия.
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

    # Глобальное назначение по принципу «лучший вариант — первым» предотвращает ситуацию, 
    # когда ранний, более общий блок занимает дескриптор, который гораздо лучше подходит для последующего блока.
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
    """Сначала располагаются полноширинные блоки, затем — левая и правая колонки (в порядке сверху вниз). 

       Небольшой вводный элемент размещает краткие заголовки (например, «Научная статья»)
       непосредственно над основным заголовком, занимающим всю ширину полосы. Подписи к таблицам,
       выровненные по центру, рассматриваются как часть полноширинного табличного блока —
       даже в тех случаях, когда сам текст подписи невелик.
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
        # Узкие блоки, расположенные над краем широкой полосы, относятся к начальной части публикации (например, 
        # сведения об авторах и метаданные, размещенные по центру на первой странице), а не к двухколоночному 
        # основному тексту. Их следует группировать вместе с широкими блоками.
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
    """Разбивает раздел со списком литературы так, чтобы каждая запись [n] 
       представляла собой отдельный элемент списка в формате Markdown.
    """
    text = " ".join(value.split())
    if not text:
        return []
    matches = list(_REFERENCE_RE.finditer(text))
    if len(matches) < 2:
        return ["- " + text] if text else []

    prefix = text[: matches[0].start()].strip()
    # Сохраняет якорные метки (например, <span id="page-8-0"></span>), расположенные перед первой ссылкой. 
    # Весь остальной текст, предшествующий ссылке, также сохраняется — он не удаляется на основании каких-либо предположений.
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
    """Разделяет объединенные заголовки заключительных разделов и библиографические записи. 

    Механизм обнаружения основан на анализе содержания, а не на привязке к конкретному номеру страницы; 
    благодаря этому один и тот же алгоритм корректно работает даже в тех случаях, когда в другой статье 
    количество страниц отличается или раздел «Список литературы» начинается раньше или позже.
    """
    combined_index = next(
        (i for i, unit in enumerate(units) if _BACKMATTER_HEADING_RE.search(unit.text)),
        None,
    )
    if combined_index is not None:
        combined = _strip_list_prefix(units[combined_index].text)
        matches = list(_BACKMATTER_HEADING_RE.finditer(combined))
        rebuilt: list[MarkdownUnit] = units[:combined_index]
        source_element_id = units[combined_index].element_id
        reference_text = ""
        references_detected = False
        for idx, match in enumerate(matches):
            heading = re.sub(r"\s+", " ", match.group("heading")).strip()
            start = match.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(combined)
            body = combined[start:end].strip()
            # Это заголовки разделов в PDF-файле, а не новый контент.
            rebuilt.append(MarkdownUnit(
                text=f"### {heading}",
                original_index=units[combined_index].original_index,
                element_id=source_element_id,
            ))
            source_element_id = None
            if heading.casefold().endswith("conclusions") or heading.casefold() != "references":
                if body:
                    rebuilt.append(MarkdownUnit(text=body, original_index=units[combined_index].original_index))
            else:
                references_detected = True
                reference_text = body
                # Включает все последующие элементы списка в формате Markdown (или строки продолжения) 
                # с этой страницы; они относятся к тому же разделу «Список литературы».
                for extra in units[combined_index + 1:]:
                    extra_text = _strip_list_prefix(extra.text)
                    if extra_text:
                        reference_text += " " + extra_text
                break
        if references_detected and reference_text:
            refs = _split_references(reference_text)
            for ref in refs:
                rebuilt.append(MarkdownUnit(
                    text=ref,
                    original_index=units[combined_index].original_index,
                    element_id=source_element_id,
                ))
                source_element_id = None
            return rebuilt, {
                "headings_split": len(matches),
                "references_split": len(refs),
                "backmatter_detected": True,
                "references_started": True,
            }
        # Если заголовок «Список литературы» представляет собой отдельный блок, за которым не следует текст, 
        # сохраняет последующие блоки; возможно, библиография продолжится на одной из следующих страниц.
        rebuilt.extend(units[combined_index + 1:])
        return rebuilt, {
            "headings_split": len(matches),
            "references_split": 0,
            "backmatter_detected": True,
            "references_started": references_started or any(
                m.group("heading").casefold() == "references" for m in matches
            ),
        }

    # На последующих страницах нумерованные пункты библиографии могут продолжаться без повторного заголовка «Список литературы» (References). 
    # Разрыв допустим только в том случае, если на предыдущей странице уже было обозначено начало библиографии, 
    # а текущая страница начинается с пункта [n].
    if references_started and units:
        first_text = _strip_list_prefix(units[0].text)
        if _REFERENCE_PAGE_START_RE.match(first_text):
            combined_parts = [_strip_list_prefix(unit.text) for unit in units if unit.text.strip()]
            combined = " ".join(part for part in combined_parts if part)
            refs = _split_references(combined)
            if refs:
                old_ids = [unit.element_id for unit in units]
                rebuilt = [
                    MarkdownUnit(
                        text=ref,
                        original_index=i,
                        element_id=old_ids[i] if i < len(old_ids) else None,
                    )
                    for i, ref in enumerate(refs)
                ]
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


def _render_units(
    units: Sequence[MarkdownUnit],
    element_ids: Sequence[str],
) -> str:
    """Render Markdown units with an HTML element_id comment before each block."""
    if len(units) != len(element_ids):
        raise ValueError("Every Markdown unit must have exactly one element_id")

    rendered: list[str] = []
    for unit, element_id in zip(units, element_ids):
        content = unit.text.strip()
        if content:
            rendered.append(f"<!-- element_id: {element_id} -->\n{content}")
    return "\n\n".join(rendered)


def _render_page(
    marker: str,
    units: Sequence[MarkdownUnit],
    element_ids: Sequence[str],
) -> str:
    body = _render_units(units, element_ids)
    if marker:
        return marker + ("\n\n" + body if body else "")
    return body


def _render_page_without_ids(marker: str, units: Sequence[MarkdownUnit]) -> str:
    """Render a page as the previous postprocessor did, without ID comments."""
    body = "\n\n".join(unit.text.strip() for unit in units if unit.text.strip())
    if marker:
        return marker + ("\n\n" + body if body else "")
    return body


def _normalize_identifier(value: str, *, fallback: str) -> str:
    """Normalize an identifier for safe use in an HTML comment."""
    normalized = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value).strip()).strip("_-")
    return normalized or fallback


def _assign_element_id(
    unit: MarkdownUnit,
    *,
    prefix: str,
    used_ids: set[str],
    next_sequence: int,
) -> tuple[str, int]:
    """Reuse a valid existing ID or generate a unique ID for a Markdown unit."""
    if unit.element_id:
        element_id = _normalize_identifier(unit.element_id, fallback="element")
        if element_id in used_ids:
            raise ValueError(f"Duplicate element_id found in Markdown: {element_id}")
    else:
        while f"{prefix}_el{next_sequence:06d}" in used_ids:
            next_sequence += 1
        element_id = f"{prefix}_el{next_sequence:06d}"
        next_sequence += 1

    used_ids.add(element_id)
    unit.element_id = element_id
    return element_id, next_sequence


_ELEMENT_TYPE_BY_MARKER = {
    "title": "heading",
    "sectionheader": "heading",
    "heading": "heading",
    "heading1": "heading",
    "heading2": "heading",
    "heading3": "heading",
    "text": "paragraph",
    "textinline": "paragraph",
    "textblock": "paragraph",
    "narrativetext": "paragraph",
    "plaintext": "paragraph",
    "listitem": "list_item",
    "table": "table",
    "picture": "image",
    "figure": "image",
    "diagram": "image",
    "caption": "caption",
    "equation": "equation",
    "formula": "equation",
    "pageheader": "header",
    "header": "header",
    "pagefooter": "footer",
    "footer": "footer",
}


def _infer_markdown_element_type(unit: MarkdownUnit) -> str:
    """Infer a normalized element type when there is no Marker match."""
    text = unit.text.strip()
    if _IMAGE_RE.search(text):
        return "image"
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines and all(line.startswith("|") for line in lines):
        return "table"
    if lines and re.match(r"^#{1,6}\s+", lines[0]):
        return "heading"
    if lines and _is_bullet_start(lines[0]):
        return "list_item"
    if text.startswith(("$$", r"\[", r"\begin{")):
        return "equation"
    return "paragraph"


def _build_element_metadata(
    unit: MarkdownUnit,
    *,
    element_id: str,
    document_id: str,
    unit_id: str,
    page_index: int | None,
    source_page_start: int,
    reading_order: int,
    descriptor_lookup: Mapping[str, JsonDescriptor],
    match_attempted: bool = True,
    match_reason: str | None = None,
) -> dict[str, Any]:
    """Build metadata for one final Markdown unit without duplicating its text."""
    source_ids = list(unit.matched_node_ids or [])
    if not source_ids and unit.matched_node_id:
        source_ids = [unit.matched_node_id]

    source_elements: list[dict[str, Any]] = []
    source_types: list[str] = []
    for source_id in source_ids:
        descriptor = descriptor_lookup.get(source_id)
        if descriptor is None:
            source_elements.append({
                "source_element_id": source_id,
                "source_type": None,
                "bbox": None,
                "synthetic": None,
            })
            continue
        source_types.append(descriptor.block_type)
        source_elements.append({
            "source_element_id": descriptor.node_id,
            "source_type": descriptor.block_type,
            "bbox": list(descriptor.bbox) if descriptor.bbox else None,
            "synthetic": descriptor.synthetic,
        })

    normalized_marker_types = [
        _ELEMENT_TYPE_BY_MARKER.get(block_type.casefold())
        for block_type in source_types
    ]
    normalized_marker_types = [value for value in normalized_marker_types if value]

    if (
        unit.matched_block_type
        and unit.matched_block_type.casefold() in _ELEMENT_TYPE_BY_MARKER
    ):
        element_type = _ELEMENT_TYPE_BY_MARKER[unit.matched_block_type.casefold()]
    elif normalized_marker_types and len(set(normalized_marker_types)) == 1:
        element_type = normalized_marker_types[0]
    else:
        element_type = _infer_markdown_element_type(unit)

    asset_paths: list[str] = []
    for match in _IMAGE_RE.finditer(unit.text):
        raw_path = match.group("path").strip().strip("<>")
        if re.match(r"^(?:https?:|data:)", raw_path, re.I):
            continue
        try:
            safe_path = _safe_asset_path(raw_path).as_posix()
        except ValueError:
            continue
        if safe_path not in asset_paths:
            asset_paths.append(safe_path)

    if not match_attempted:
        match_status = "not_attempted"
        match_reason = match_reason or "matching_skipped"
    elif not source_ids:
        match_status = "unmatched"
        match_reason = match_reason or "no_marker_match"
    elif len(source_ids) > 1:
        match_status = "composite"
        match_reason = None
    else:
        match_status = "matched"
        match_reason = None

    bbox = list(unit.bbox) if len(source_ids) == 1 and unit.bbox else None

    return {
        "element_id": element_id,
        "document_id": document_id,
        "unit_id": unit_id,
        "element_type": element_type,
        "source_element_ids": source_ids,
        "source_block_types": list(dict.fromkeys(source_types)),
        "unit_page_number": page_index + 1 if page_index is not None else None,
        "source_pdf_page_number": (
            source_page_start + page_index if page_index is not None else None
        ),
        "reading_order": reading_order,
        "bbox": bbox,
        "source_elements": source_elements,
        "match_status": match_status,
        "match_reason": match_reason,
        "match_score": unit.match_score,
        "layout_class": unit.layout_class,
        "asset_paths": asset_paths,
        "markdown_anchor": element_id,
    }


def _safe_asset_path(name: str) -> Path:
    """Возвращает безопасный относительный путь к активу; отказывается от обходных и абсолютных путей."""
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
    """Загружает Markdown из памяти или по пути, указанному в устаревшем аргументе."""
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
            raise FileNotFoundError(f"Файл Markdown не найден: {path}")
        return path.read_text(encoding="utf-8-sig"), path.name

    raise ValueError("Передайте markdown_text или markdown_path")


def _load_json_input(
    merged_json_data: Mapping[str, Any] | str | bytes | bytearray | Path | None,
    merged_json_path: str | Path | None,
) -> tuple[dict[str, Any], str | None]:
    """Загружает объединенный JSON из памяти, текст/байты JSON или устаревший путь к файлу."""
    value: Any = merged_json_data
    source_name: str | None = None

    if value is None and merged_json_path is not None:
        path = Path(merged_json_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Объединенный JSON-файл не найден: {path}")
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        source_name = path.name

    elif isinstance(value, Path):
        path = value.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Объединенный JSON-файл не найден: {path}")
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        source_name = path.name

    elif isinstance(value, (bytes, bytearray)):
        value = json.loads(bytes(value).decode("utf-8-sig"))

    elif isinstance(value, str):
        # Обратная совместимость для позиционного ввода пути.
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
        raise TypeError("Параметр merged_json_data должен быть объектом JSON или путем к нему.")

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
    elements_path: str | Path | None = None,
    save_assets: bool = True,
    min_match_score: float = 0.48,
    wide_width_ratio: float = 0.55,
    reorder_pages: bool = True,
    split_backmatter: bool = True,
    source_page_start: int = 1,
    document_id: str | None = None,
    unit_id: str | None = None,
) -> dict[str, Any]:
    """Постобработка Markdown с использованием геометрических данных Marker; по умолчанию выполняется в оперативной памяти.

    Рекомендуемый вариант использования:

    result = postprocess_markdown(
                extracted["markdown_text"],
                extracted["merged_json_data"],
                assets=extracted["assets"],
                source_name="book.pdf",
                output=False,
                )

    Аргументы:
    markdown_text: Строка в формате Markdown, полученная из ``extract_pdf``. \n
                   Для удобства можно передать путь к файлу (тип Path), однако для передачи пути в виде \n
                   строки следует использовать параметр ``markdown_path``. \n
    merged_json_data: Объединенные JSON-данные Marker, полученные из ``extract_pdf``. \n
                      Также допускается передача JSON в виде текста, байтов или пути к файлу (Path). \n
    assets: Изображения, хранящиеся в оперативной памяти (получены из ``extract_pdf``; словарь: относительный путь -> байты). \n
    source_name: Имя исходного PDF-файла; используется для именования выходных файлов и диагностики. \n
    output: Если ``False`` (по умолчанию), файлы и директории не создаются. \n
            Если ``True``, сохраняются обработанный Markdown, JSON-файл с диагностическими данными и (по умолчанию) изображения. 
    output_dir: Обязательный параметр, если ``output=True``. \n
    markdown_path / merged_json_path: Аргументы для ввода данных из файлов (сохранены для обратной совместимости). \n
    output_path / report_path: Необязательные явные пути для выходных файлов; используются только при ``output=True``. \n
    save_assets: Если ``True`` (при ``output=True``), сохраняет переданные изображения на диск. \n
    min_match_score: Минимальный порог совпадения текста (от 0 до 1). \n
    wide_width_ratio: Доля ширины страницы, используемая для классификации блоков, занимающих всю ширину страницы. \n
    ​​reorder_pages: Выполнение переупорядочивания страниц на основе геометрических данных (если это безопасно). \n
    split_backmatter: Отделение распознанных заключительных разделов (backmatter) и списка литературы.
    source_page_start: Номер первой страницы обрабатываемого PDF в исходном документе.
    document_id: ID логического документа (статья или книга).
    unit_id: ID обрабатываемой единицы (статья или глава).

    Возвращаемые значения:
    ``markdown_text``, ``merged_json_data``, ``assets``, ``report``, ``changed``, \n
    а также (при необходимости) пути к выходным файлам. Исходные объекты не изменяются.
    """
    if not 0.0 <= min_match_score <= 1.0:
        raise ValueError("min_match_score must be between 0 and 1")
    if not 0.3 <= wide_width_ratio <= 0.9:
        raise ValueError("wide_width_ratio must be between 0.3 and 0.9")
    if (
        isinstance(source_page_start, bool)
        or not isinstance(source_page_start, int)
        or source_page_start < 1
    ):
        raise ValueError("source_page_start must be a positive integer")

    if not output and (
        output_path is not None or report_path is not None or elements_path is not None
    ):
        raise ValueError(
            "output_path/report_path/elements_path require output=True. "
            "Параметр output_dir можно указать в режиме работы в памяти (in-memory mode), но он не будет создан или использован."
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
            "Объединенный JSON должен содержать массив `children` верхнего уровня, состоящий из узлов страниц."
        )

    source_label = source_name or markdown_input_name or json_input_name or "document.pdf"
    source_basename = str(source_label).replace("\\", "/").rsplit("/", 1)[-1]
    inferred_id = _normalize_identifier(Path(source_basename).stem, fallback="document")
    resolved_document_id = _normalize_identifier(
        document_id if document_id is not None else inferred_id,
        fallback="document",
    )
    resolved_unit_id = _normalize_identifier(
        unit_id if unit_id is not None else resolved_document_id,
        fallback=resolved_document_id,
    )
    element_id_prefix = (
        resolved_unit_id
        if resolved_unit_id == resolved_document_id
        else f"{resolved_document_id}_{resolved_unit_id}"
    )

    asset_data: dict[str, bytes] = {}
    for name, data in (assets or {}).items():
        safe_name = _safe_asset_path(str(name)).as_posix()
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError(f"Asset {name!r} must contain bytes")
        asset_data[safe_name] = bytes(data)

    prefix, pages = _split_markdown_pages(markdown)
    plain_prefix = prefix
    output_pages: list[str] = []
    plain_output_pages: list[str] = []
    page_reports: list[dict[str, Any]] = []
    elements: list[dict[str, Any]] = []
    reading_order = 1
    next_element_sequence = 1
    used_element_ids: set[str] = set()
    references_started = False

    # Document-level prefix content is also represented in elements.json.
    if prefix.strip():
        prefix_units = _split_markdown_units(prefix)
        prefix_ids: list[str] = []
        for unit in prefix_units:
            element_id, next_element_sequence = _assign_element_id(
                unit,
                prefix=element_id_prefix,
                used_ids=used_element_ids,
                next_sequence=next_element_sequence,
            )
            prefix_ids.append(element_id)
            elements.append(_build_element_metadata(
                unit,
                element_id=element_id,
                document_id=resolved_document_id,
                unit_id=resolved_unit_id,
                page_index=None,
                source_page_start=source_page_start,
                reading_order=reading_order,
                descriptor_lookup={},
                match_attempted=False,
                match_reason="document_prefix_without_page_mapping",
            ))
            reading_order += 1
        prefix = _render_units(prefix_units, prefix_ids)

    for page_index, marker, body in pages:
        units = _split_markdown_units(body)
        original_units = list(units)
        json_page = (
            json_pages[page_index]
            if 0 <= page_index < len(json_pages)
            else None
        )

        if json_page is None:
            page_ids: list[str] = []
            page_statuses: Counter[str] = Counter()
            for unit in units:
                element_id, next_element_sequence = _assign_element_id(
                    unit,
                    prefix=element_id_prefix,
                    used_ids=used_element_ids,
                    next_sequence=next_element_sequence,
                )
                page_ids.append(element_id)
                element = _build_element_metadata(
                    unit,
                    element_id=element_id,
                    document_id=resolved_document_id,
                    unit_id=resolved_unit_id,
                    page_index=page_index,
                    source_page_start=source_page_start,
                    reading_order=reading_order,
                    descriptor_lookup={},
                    match_attempted=False,
                    match_reason="json_page_missing",
                )
                elements.append(element)
                page_statuses[element["match_status"]] += 1
                reading_order += 1

            page_reports.append({
                "page": page_index,
                "status": "no_matching_json_page",
                "units": len(units),
                "matched_units": 0,
                "match_status_counts": dict(page_statuses),
                "unmatched_images": [],
                "order_mode": "preserved_no_json_page",
            })
            output_pages.append(_render_page(marker, units, page_ids))
            plain_output_pages.append(_render_page_without_ids(marker, units))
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
        descriptor_lookup = {descriptor.node_id: descriptor for descriptor in descriptors}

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
            match_report = _match_units(units, descriptors, min_match_score)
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

        unmatched_images = [
            unit for unit in units
            if _IMAGE_RE.search(unit.text)
            and (unit.matched_node_id is None or unit.bbox is None)
        ]

        if reorder_pages and not has_list_group and not backmatter_info["backmatter_detected"]:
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

        page_ids: list[str] = []
        page_statuses: Counter[str] = Counter()
        match_attempted = not backmatter_info["backmatter_detected"]
        match_reason = None if match_attempted else "backmatter_split"

        for unit in ordered_units:
            element_id, next_element_sequence = _assign_element_id(
                unit,
                prefix=element_id_prefix,
                used_ids=used_element_ids,
                next_sequence=next_element_sequence,
            )
            page_ids.append(element_id)
            element = _build_element_metadata(
                unit,
                element_id=element_id,
                document_id=resolved_document_id,
                unit_id=resolved_unit_id,
                page_index=page_index,
                source_page_start=source_page_start,
                reading_order=reading_order,
                descriptor_lookup=descriptor_lookup,
                match_attempted=match_attempted,
                match_reason=match_reason,
            )
            elements.append(element)
            page_statuses[element["match_status"]] += 1
            reading_order += 1

        output_pages.append(_render_page(marker, ordered_units, page_ids))
        plain_output_pages.append(_render_page_without_ids(marker, ordered_units))

        page_reports.append({
            "page": page_index,
            "status": "processed",
            "units_before": len(original_units),
            "units_after": len(ordered_units),
            "json_descriptors": len(descriptors),
            "matched_units": match_report["matched_units"],
            "match_status_counts": dict(page_statuses),
            "text_matches": match_report["text_matches"],
            "image_matches": match_report["image_matches"],
            "list_matching": match_report.get("list_matching", {}),
            "unmatched_units": match_report["unmatched_units"],
            "unmatched_images": [
                {"index": unit.original_index, "preview": unit.text[:180]}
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
    plain_result_text = (
        plain_prefix
        + ("\n\n" if plain_prefix and plain_output_pages else "")
        + "\n\n".join(plain_output_pages)
    )
    if markdown.endswith("\n"):
        if not result_text.endswith("\n"):
            result_text += "\n"
        if not plain_result_text.endswith("\n"):
            plain_result_text += "\n"
    layout_changed = plain_result_text != markdown

    output_md: Path | None = None
    output_report: Path | None = None
    output_elements: Path | None = None

    # Сверяет ссылки на изображения в формате Markdown со словарём ресурсов, хранящимся в памяти.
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

    element_type_counts = dict(Counter(element["element_type"] for element in elements))
    match_status_counts = dict(Counter(element["match_status"] for element in elements))
    exact_match_element_count = match_status_counts.get("matched", 0)
    composite_element_count = match_status_counts.get("composite", 0)
    matched_element_count = exact_match_element_count + composite_element_count
    unmatched_element_count = match_status_counts.get("unmatched", 0)
    not_attempted_element_count = match_status_counts.get("not_attempted", 0)

    report = {
        "schema_version": 4,
        "source_name": source_label,
        "document_id": resolved_document_id,
        "unit_id": resolved_unit_id,
        "element_id_prefix": element_id_prefix,
        "input_mode": "memory" if markdown_input_name is None and json_input_name is None else "mixed_or_path",
        "output_enabled": bool(output),
        "page_count_markdown": len(pages),
        "page_count_json": len(json_pages),
        "changed": layout_changed,
        "layout_changed": layout_changed,
        "element_id_comments_added": len(elements),
        "asset_count": len(asset_data),
        "referenced_asset_count": len(referenced_assets),
        "missing_assets": missing_assets,
        "element_count": len(elements),
        "matched_element_count": matched_element_count,
        "exact_match_element_count": exact_match_element_count,
        "composite_element_count": composite_element_count,
        "unmatched_element_count": unmatched_element_count,
        "not_attempted_element_count": not_attempted_element_count,
        "match_status_counts": match_status_counts,
        "element_type_counts": element_type_counts,
        "source_page_start": source_page_start,
        "list_matching": list_matching_summary,
        "settings": {
            "min_match_score": min_match_score,
            "wide_width_ratio": wide_width_ratio,
            "reorder_pages": reorder_pages,
            "split_backmatter": split_backmatter,
            "source_page_start": source_page_start,
            "document_id": resolved_document_id,
            "unit_id": resolved_unit_id,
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
        output_elements = (
            Path(elements_path).expanduser().resolve()
            if elements_path
            else output_root / "elements.json"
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
        report["elements_output"] = str(output_elements)
        report["asset_output_enabled"] = bool(save_assets)

        output_elements.parent.mkdir(parents=True, exist_ok=True)
        output_elements.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "document_id": resolved_document_id,
                    "unit_id": resolved_unit_id,
                    "elements": elements,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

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
        "elements": elements,
        "document_id": resolved_document_id,
        "unit_id": resolved_unit_id,
        "markdown_path": output_md,
        "report_path": output_report,
        "elements_path": output_elements,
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
        print(f"Elements: {result['elements_path']}")
        print(f"Report:   {result['report_path']}")
    else:
        print(result["markdown_text"])

    print(f"Changed:  {result['changed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


