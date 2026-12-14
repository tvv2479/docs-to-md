"""Hybrid PDF extractor: Marker JSON/Markdown + PyMuPDF raster-image audit.

Designed for marker-pdf 2.1.x and surya-ocr 0.23.x.

The module:
  1. Builds the Marker document once.
  2. Renders JSON and Markdown from the same in-memory document.
  3. Audits embedded raster-image placements using PyMuPDF.
  4. Adds missing raster images to the Marker JSON tree.
  5. Patches Markdown with links for recovered raster images.
  6. Reports table row/column counts and empty cells.

It does not automatically convert vector drawings into image blocks. Full-page
raster scans are recorded as page backgrounds, not inserted as illustrations,
so that they do not overlap the OCR text extracted by Marker.
"""

from __future__ import annotations

import base64
import copy
import io
import json
import logging
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

# import fitz
import pymupdf
from bs4 import BeautifulSoup


LOGGER = logging.getLogger("pdf_extractor")
IMAGE_BLOCK_TYPES = {"Picture", "Figure", "Diagram"}
CONTENT_REF_RE = re.compile(
    r"<content-ref\s+src=['\"](?P<id>[^'\"]+)['\"]\s*></content-ref>",
    flags=re.IGNORECASE,
)


@contextmanager
def _open_pdf_input(pdf_input: str | Path | bytes | bytearray | memoryview | io.BytesIO):
    """Open a PDF from either a path or an in-memory byte buffer."""
    if isinstance(pdf_input, io.BytesIO):
        doc = pymupdf.open(stream=pdf_input.getvalue(), filetype="pdf")
    elif isinstance(pdf_input, (bytes, bytearray, memoryview)):
        doc = pymupdf.open(stream=bytes(pdf_input), filetype="pdf")
    elif isinstance(pdf_input, (str, Path)):
        doc = pymupdf.open(str(Path(pdf_input).expanduser().resolve()))
    else:
        raise TypeError(
            "pdf_input must be a path, bytes, bytearray, memoryview or io.BytesIO"
        )
    try:
        yield doc
    finally:
        doc.close()


@contextmanager
def _marker_pdf_path(converter: Any, pdf_bytes: bytes):
    """Give Marker a temporary path for a memory PDF and always clean it up.

    Marker 2.1.x's PdfProvider is path-based. PdfConverter.filepath_to_str
    accepts BytesIO and creates a short-lived temporary PDF internally. The
    temporary file exists only while Marker builds/renders the document and is
    deleted when the context exits; it is never written to output_dir.
    """
    if hasattr(converter, "filepath_to_str"):
        with converter.filepath_to_str(io.BytesIO(pdf_bytes)) as temp_path:
            yield temp_path
        return

    # Compatibility fallback for Marker builds without filepath_to_str().
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", suffix=".pdf", delete=False
        ) as temp_file:
            temp_file.write(pdf_bytes)
            temp_path = temp_file.name
        yield temp_path
    finally:
        if temp_path:
            try:
                Path(temp_path).unlink(missing_ok=True)
            except OSError:
                LOGGER.warning("Could not remove Marker temporary PDF: %s", temp_path)


def _walk_blocks(block: dict[str, Any]) -> Iterable[dict[str, Any]]:
    """Yield a block and all descendants in its JSON tree."""
    yield block
    for child in block.get("children") or []:
        yield from _walk_blocks(child)


def _html_text(fragment: str | None) -> str:
    if not fragment:
        return ""
    return " ".join(BeautifulSoup(fragment, "html.parser").get_text(" ").split())


def _bbox_values(value: Iterable[float]) -> list[float]:
    vals = [float(v) for v in value]
    if len(vals) != 4:
        raise ValueError(f"Expected 4 bbox coordinates, received: {value!r}")
    return vals


def _overlap_metrics(a: Iterable[float], b: Iterable[float]) -> tuple[float, float]:
    """Return (coverage of a by b, IoU) for two axis-aligned boxes."""
    ax0, ay0, ax1, ay1 = _bbox_values(a)
    bx0, by0, bx1, by1 = _bbox_values(b)

    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    intersection = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)

    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    coverage = intersection / area_a if area_a else 0.0
    union = area_a + area_b - intersection
    iou = intersection / union if union else 0.0
    return coverage, iou


def _marker_visual_blocks(page_block: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        block
        for block in _walk_blocks(page_block)
        if block.get("block_type") in IMAGE_BLOCK_TYPES and block.get("bbox")
    ]


def _match_images_to_marker(
    pdf_image_infos: list[dict[str, Any]],
    marker_blocks: list[dict[str, Any]],
    *,
    min_coverage: float,
    min_iou: float,
) -> dict[int, tuple[int, float, float]]:
    """Greedy one-to-one placement matching; result maps image index to block."""
    candidates: list[tuple[float, float, int, int]] = []
    for image_idx, image_info in enumerate(pdf_image_infos):
        for block_idx, block in enumerate(marker_blocks):
            coverage, iou = _overlap_metrics(image_info["bbox"], block["bbox"])
            if coverage >= min_coverage or iou >= min_iou:
                candidates.append((coverage, iou, image_idx, block_idx))

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    used_images: set[int] = set()
    used_blocks: set[int] = set()
    matches: dict[int, tuple[int, float, float]] = {}

    for coverage, iou, image_idx, block_idx in candidates:
        if image_idx in used_images or block_idx in used_blocks:
            continue
        used_images.add(image_idx)
        used_blocks.add(block_idx)
        matches[image_idx] = (block_idx, coverage, iou)

    return matches


def _is_page_background(
    bbox: Iterable[float],
    page_rect: pymupdf.Rect,
    *,
    min_area_ratio: float,
    min_width_ratio: float,
    min_height_ratio: float,
) -> bool:
    x0, y0, x1, y1 = _bbox_values(bbox)
    image_width = max(0.0, x1 - x0)
    image_height = max(0.0, y1 - y0)
    page_area = max(1.0, page_rect.width * page_rect.height)
    area_ratio = (image_width * image_height) / page_area
    return (
        area_ratio >= min_area_ratio
        and image_width / max(1.0, page_rect.width) >= min_width_ratio
        and image_height / max(1.0, page_rect.height) >= min_height_ratio
    )


def _extract_image_bytes(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    image_info: dict[str, Any],
    *,
    fallback_scale: float = 2.0,
) -> tuple[bytes, str]:
    """Extract the placed image; render its bbox if no usable XREF exists."""
    xref = int(image_info.get("xref") or 0)
    if xref > 0:
        extracted = doc.extract_image(xref)
        image_bytes = extracted["image"]
        extension = extracted.get("ext", "png").lower()

        # Preserve transparency when the PDF stores an explicit soft mask.
        smask = 0
        for item in page.get_images(full=True):
            if int(item[0]) == xref and len(item) > 1:
                smask = int(item[1] or 0)
                break
        if smask > 0:
            try:
                base_pix = pymupdf.Pixmap(doc, xref)
                mask_pix = pymupdf.Pixmap(doc, smask)
                combined = pymupdf.Pixmap(base_pix, mask_pix)
                image_bytes = combined.tobytes("png")
                extension = "png"
            except Exception as exc:  # retain the original extracted image
                LOGGER.warning("Could not combine soft mask for XREF %s: %s", xref, exc)

        return image_bytes, extension

    # Inline images may have xref=0. Crop/render only their placement rectangle.
    clip = pymupdf.Rect(*image_info["bbox"]) & page.rect
    if clip.is_empty:
        raise ValueError(f"Image has an empty placement bbox: {image_info['bbox']}")
    pix = page.get_pixmap(
        matrix=pymupdf.Matrix(fallback_scale, fallback_scale),
        clip=clip,
        alpha=False,
    )
    return pix.tobytes("png"), "png"


def _safe_relative_path(name: str) -> Path:
    """Convert a renderer asset name into a safe relative filesystem path."""
    normalized = name.replace("\\", "/").lstrip("/")
    parts = [part for part in PurePosixPath(normalized).parts if part not in ("", ".", "..")]
    if not parts:
        raise ValueError(f"Unsafe or empty asset path: {name!r}")
    return Path(*parts)


def _all_ids(page_block: dict[str, Any]) -> set[str]:
    return {str(block.get("id", "")) for block in _walk_blocks(page_block)}


def _next_picture_id(page_index: int, page_block: dict[str, Any]) -> str:
    prefix = f"/page/{page_index}/Picture/"
    used: set[int] = set()
    for block_id in _all_ids(page_block):
        if block_id.startswith(prefix):
            suffix = block_id[len(prefix):]
            if suffix.isdigit():
                used.add(int(suffix))
    candidate = 0
    while candidate in used:
        candidate += 1
    return f"{prefix}{candidate}"


def _horizontal_overlap_ratio(a: list[float], b: list[float]) -> float:
    overlap = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    min_width = min(max(0.0, a[2] - a[0]), max(0.0, b[2] - b[0]))
    return overlap / min_width if min_width else 0.0


def _find_insertion_index(children: list[dict[str, Any]], image_bbox: list[float]) -> int:
    """Place an image before the nearest following block, preferably same column."""
    image_bottom = image_bbox[3]
    candidates: list[tuple[float, float, int]] = []
    fallback: list[tuple[float, int]] = []

    for idx, child in enumerate(children):
        bbox = child.get("bbox")
        if not bbox:
            continue
        child_bbox = _bbox_values(bbox)
        if child_bbox[1] >= image_bottom - 2.0:
            gap = max(0.0, child_bbox[1] - image_bottom)
            horizontal = _horizontal_overlap_ratio(image_bbox, child_bbox)
            candidates.append((gap, -horizontal, idx))
            fallback.append((gap, idx))

    if candidates:
        same_column = [item for item in candidates if -item[1] >= 0.10]
        if same_column:
            return min(same_column)[2]
        return min(candidates)[2]
    if fallback:
        return min(fallback)[1]
    return len(children)


def _insert_content_ref(
    page_block: dict[str, Any],
    new_block_id: str,
    next_block_id: str | None,
    previous_block_id: str | None,
) -> None:
    page_html = page_block.get("html") or ""
    new_ref = f"<content-ref src='{new_block_id}'></content-ref>"

    def pattern_for(block_id: str) -> re.Pattern[str]:
        return re.compile(
            r"(<content-ref\s+src=['\"]"
            + re.escape(block_id)
            + r"['\"]\s*></content-ref>)",
            flags=re.IGNORECASE,
        )

    if next_block_id:
        updated, count = pattern_for(next_block_id).subn(
            lambda match: new_ref + match.group(1), page_html, count=1
        )
        if count:
            page_block["html"] = updated
            return

    if previous_block_id:
        updated, count = pattern_for(previous_block_id).subn(
            lambda match: match.group(1) + new_ref, page_html, count=1
        )
        if count:
            page_block["html"] = updated
            return

    page_block["html"] = page_html + new_ref


def _insert_recovered_picture(
    page_block: dict[str, Any],
    page_index: int,
    image_bbox: list[float],
    image_bytes: bytes,
    *,
    extension: str,
) -> tuple[dict[str, Any], str | None]:
    children = page_block.setdefault("children", [])
    insert_at = _find_insertion_index(children, image_bbox)
    next_block = children[insert_at] if insert_at < len(children) else None
    previous_block = children[insert_at - 1] if insert_at > 0 else None

    block_id = _next_picture_id(page_index, page_block)
    x0, y0, x1, y1 = image_bbox
    section_source = next_block or previous_block or {}
    section_hierarchy = copy.deepcopy(section_source.get("section_hierarchy") or {})

    picture_block = {
        "id": block_id,
        "block_type": "Picture",
        "html": "",
        "polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        "bbox": image_bbox,
        "children": None,
        "section_hierarchy": section_hierarchy,
        "images": {
            block_id: base64.b64encode(image_bytes).decode("ascii")
        },
    }

    page_block["children"].insert(insert_at, picture_block)
    _insert_content_ref(
        page_block,
        block_id,
        str(next_block.get("id")) if next_block else None,
        str(previous_block.get("id")) if previous_block else None,
    )

    # Use the next block as a Markdown insertion anchor (usually the figure caption).
    anchor_text = _html_text(next_block.get("html")) if next_block else ""
    if not anchor_text and previous_block:
        anchor_text = _html_text(previous_block.get("html"))

    return picture_block, anchor_text


def _patch_markdown_with_recovered_images(
    markdown: str,
    recovered: list[dict[str, Any]],
) -> str:
    """Insert recovered image links before their nearest text/caption anchor."""
    # Insert from bottom to top so earlier offsets remain valid.
    insertions: list[tuple[int, str]] = []
    for item in recovered:
        anchor = item.get("anchor_text", "").strip()
        image_md = f"![Recovered image, page {item['page']}]({item['asset_relpath']})\n\n"
        if anchor:
            position = markdown.find(anchor)
            if position >= 0:
                line_start = markdown.rfind("\n", 0, position) + 1
                insertions.append((line_start, image_md))
                continue

        # Fallback: put the image at the beginning of the corresponding paginated section.
        # Marker page ids in paginated Markdown are zero-based ({0} is page 1).
        page_marker_id = int(item["page"]) - 1
        page_marker = re.compile(
            r"(?m)^\s*\{" + str(page_marker_id) + r"\}" + r"-{8,}\s*$"
        )
        match = page_marker.search(markdown)
        if match:
            insertions.append((match.end(), "\n\n" + image_md))
        else:
            insertions.append((len(markdown), "\n\n" + image_md))

    for position, content in sorted(insertions, key=lambda pair: pair[0], reverse=True):
        markdown = markdown[:position] + content + markdown[position:]
    return markdown


def _table_audit(data: dict[str, Any]) -> list[dict[str, Any]]:
    audits: list[dict[str, Any]] = []
    for page in data.get("children", []):
        for block in _walk_blocks(page):
            if block.get("block_type") != "Table":
                continue
            soup = BeautifulSoup(block.get("html") or "", "html.parser")
            rows = soup.find_all("tr")
            row_lengths: list[int] = []
            empty_cells: list[dict[str, int]] = []
            for row_index, row in enumerate(rows, start=1):
                cells = row.find_all(["th", "td"], recursive=False)
                row_lengths.append(len(cells))
                for cell_index, cell in enumerate(cells, start=1):
                    if not cell.get_text(" ", strip=True):
                        empty_cells.append({"row": row_index, "column": cell_index})
            page_match = re.search(r"/page/(\d+)/", str(block.get("id", "")))
            audits.append({
                "block_id": block.get("id"),
                "page": int(page_match.group(1)) + 1 if page_match else None,
                "rows": len(rows),
                "columns_per_row": row_lengths,
                "max_columns": max(row_lengths, default=0),
                "empty_cells": empty_cells,
                "html_present": bool(block.get("html")),
            })
    return audits


def merge_missing_raster_images(
    marker_json: dict[str, Any],
    pdf_input: str | Path | bytes | bytearray | memoryview | io.BytesIO,
    output_dir: str | Path | None = None,
    *,
    output: bool = False,
    asset_store: dict[str, bytes] | None = None,
    pdf_label: str | None = None,
    min_coverage: float = 0.75,
    min_iou: float = 0.50,
    page_background_area_ratio: float = 0.65,
    page_background_width_ratio: float = 0.80,
    page_background_height_ratio: float = 0.80,
    fallback_scale: float = 2.0,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Merge missing PDF raster placements into Marker JSON.

    The PDF and recovered images are processed in memory by default. If
    ``output=True``, recovered assets are also written under output_dir/assets.
    ``asset_store`` receives ``relative_asset_path -> image_bytes`` regardless
    of output mode, so a caller can pass the images to the next pipeline stage.

    Returns (merged_json_dict, audit_dict, recovered_image_records).
    """
    if output:
        if output_dir is None:
            raise ValueError("output_dir is required when output=True")
        output_root = Path(output_dir).expanduser().resolve()
        assets_dir = output_root / "assets"
        assets_dir.mkdir(parents=True, exist_ok=True)
    else:
        output_root = None
        assets_dir = None

    if asset_store is None:
        asset_store = {}

    if pdf_label:
        display_pdf = pdf_label
    elif isinstance(pdf_input, (str, Path)):
        display_pdf = str(Path(pdf_input).expanduser().resolve())
    else:
        display_pdf = "<in-memory PDF>"

    merged = copy.deepcopy(marker_json)
    pages = merged.get("children", [])

    with _open_pdf_input(pdf_input) as doc:
        if len(pages) != len(doc):
            raise ValueError(
                f"Page count mismatch: Marker JSON has {len(pages)} pages, PDF has {len(doc)}"
            )

        audit_pages: list[dict[str, Any]] = []
        recovered: list[dict[str, Any]] = []
        background_images: list[dict[str, Any]] = []
        extraction_errors: list[dict[str, Any]] = []

        for page_index, pdf_page in enumerate(doc):
            marker_page = pages[page_index]
            pdf_images = pdf_page.get_image_info(xrefs=True)
            marker_visual = _marker_visual_blocks(marker_page)
            matches = _match_images_to_marker(
                pdf_images,
                marker_visual,
                min_coverage=min_coverage,
                min_iou=min_iou,
            )

            page_matched = 0
            page_recovered = 0
            page_backgrounds = 0
            page_errors = 0

            for image_index, image_info in enumerate(pdf_images, start=1):
                image_bbox = _bbox_values(image_info["bbox"])

                if _is_page_background(
                    image_bbox,
                    pdf_page.rect,
                    min_area_ratio=page_background_area_ratio,
                    min_width_ratio=page_background_width_ratio,
                    min_height_ratio=page_background_height_ratio,
                ):
                    page_backgrounds += 1
                    background_images.append({
                        "page": page_index + 1,
                        "xref": int(image_info.get("xref") or 0),
                        "bbox": image_bbox,
                        "reason": (
                            "page-sized raster; retained as page background, "
                            "not inserted as Picture"
                        ),
                    })
                    continue

                if image_index - 1 in matches:
                    page_matched += 1
                    continue

                try:
                    image_bytes, extension = _extract_image_bytes(
                        doc,
                        pdf_page,
                        image_info,
                        fallback_scale=fallback_scale,
                    )

                    asset_name = (
                        f"pdf_page_{page_index + 1:03d}_image_"
                        f"{image_index:03d}.{extension}"
                    )
                    asset_relpath = f"assets/{asset_name}"
                    asset_store[asset_relpath] = image_bytes

                    if output and assets_dir is not None:
                        (assets_dir / asset_name).write_bytes(image_bytes)

                    picture_block, anchor_text = _insert_recovered_picture(
                        marker_page,
                        page_index,
                        image_bbox,
                        image_bytes,
                        extension=extension,
                    )

                    recovered.append({
                        "page": page_index + 1,
                        "xref": int(image_info.get("xref") or 0),
                        "width": int(image_info.get("width") or 0),
                        "height": int(image_info.get("height") or 0),
                        "bbox": image_bbox,
                        "block_id": picture_block["id"],
                        "asset_relpath": asset_relpath,
                        "anchor_text": anchor_text,
                        "source": "PyMuPDF",
                    })
                    page_recovered += 1

                except Exception as exc:
                    page_errors += 1
                    extraction_errors.append({
                        "page": page_index + 1,
                        "image_index": image_index,
                        "xref": int(image_info.get("xref") or 0),
                        "error": repr(exc),
                    })
                    LOGGER.exception(
                        "Could not recover image %s on page %s",
                        image_index,
                        page_index + 1,
                    )

            audit_pages.append({
                "page": page_index + 1,
                "pdf_image_placements": len(pdf_images),
                "marker_visual_blocks": len(marker_visual),
                "matched": page_matched,
                "recovered": page_recovered,
                "page_backgrounds_skipped": page_backgrounds,
                "extraction_errors": page_errors,
                "vector_drawing_count": len(pdf_page.get_drawings()),
            })

    pdf_image_placements = sum(
        p["pdf_image_placements"] for p in audit_pages
    )
    marker_visual_before = sum(
        p["marker_visual_blocks"] for p in audit_pages
    )
    matched_count = sum(
        p["matched"] for p in audit_pages
    )
    background_count = len(background_images)
    non_background_count = pdf_image_placements - background_count

    audit = {
        "pdf": display_pdf,
        "page_count": len(pages),
        "pdf_image_placements": pdf_image_placements,
        "marker_visual_blocks_before_merge": marker_visual_before,
        "marker_visual_blocks_after_merge": marker_visual_before + len(recovered),
        "matched": matched_count,
        "recovered": len(recovered),
        "unmatched_after_merge": max(
            0,
            non_background_count
            - matched_count
            - len(recovered)
            - len(extraction_errors),
        ),
        "page_backgrounds_skipped": background_count,
        "extraction_errors": extraction_errors,
        "pages": audit_pages,
        "background_images": background_images,
        "recovered_images": recovered,
        "tables": _table_audit(merged),
    }

    return merged, audit, recovered


def _collect_markdown_images(
    images: dict[str, Any],
) -> tuple[dict[str, str], dict[str, bytes]]:
    """Convert Marker PIL images to in-memory bytes without writing files."""
    renamed: dict[str, str] = {}
    assets: dict[str, bytes] = {}

    for name, image in (images or {}).items():
        relative = _safe_relative_path(str(name)).as_posix()
        extension = Path(relative).suffix.lower().lstrip(".") or "png"
        image_format = {
            "jpg": "JPEG",
            "jpeg": "JPEG",
            "png": "PNG",
            "webp": "WEBP",
            "tif": "TIFF",
            "tiff": "TIFF",
        }.get(extension, "PNG")

        if hasattr(image, "mode") and image.mode not in ("RGB", "RGBA"):
            image = image.convert("RGB")

        buffer = io.BytesIO()
        image.save(buffer, format=image_format)

        renamed[str(name)] = relative
        assets[relative] = buffer.getvalue()

    return renamed, assets


def _write_assets(
    assets: dict[str, bytes],
    output_dir: Path,
) -> None:
    """Persist in-memory assets only when the caller explicitly requests output."""
    for relative_name, data in assets.items():
        relative = _safe_relative_path(relative_name)
        destination = output_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)


def extract_pdf(
    pdf_input: str | Path | bytes | bytearray | memoryview | io.BytesIO,
    output_dir: str | Path | None = None,
    artifact_dict: dict[str, Any] | None = None,
    *,
    output: bool = False,
    source_name: str | None = None,
    min_recon_score: float | None = 1.01,
    config_overrides: dict[str, Any] | None = None,
    min_coverage: float = 0.75,
    min_iou: float = 0.50,
) -> dict[str, Any]:
    """Выполните Marker и вощзвращение результатов в память; 
    Результаты сохраняются, только если задано output=True.

    Аргументы:
        pdf_input: исходный путь PDF или байты, возвращаемые preprocess_pdf().
        output_dir: Oвыходная папка. Требуется только в том случае, если output=True.
        artifact_dict: уже инициализированный словарь модели маркера. Повторное использование 
                       одиного и того же словаря для каждого PDF-файла в пакете.
        output: если значение равно False (по умолчанию), не создаются выходные файлы или папки. 
                Если True, сохраняется Markdown, JSON, ресурсы аудита и изображений.
        source_name: исходное имя файла, если pdf_input имеет размер байт; используется для журналов 
                     и именование выходов.
    Возвращаемые данные:
        Объекты в оперативной памяти: ``markdown``, ``marker_json``, ``merged_json``, 
        ``assets`` (относительный путь к ресурсу —> байты), отчет о проверке (audit report), 
        а также (опционально) пути к выходным файлам.

    В Marker версии 2.1.x используется PDF-провайдер, работающий с путями к файлам. 
    При передаче данных в формате байтов (например, через `BytesIO(...)`) конвертер создает временный 
    PDF-файл в операционной системе, удаляет его сразу после завершения отрисовки документа и не оставляет 
    никаких промежуточных файлов в директории вывода (`output_dir`). 
    В самом конвейере приложения между отдельными модулями передаются именно байтовые данные.
    """
    if artifact_dict is None:
        raise ValueError(
            "artifact_dict is required. Start the Surya inference manager once and pass its model dictionary."
        )

    if output:
        if output_dir is None:
            raise ValueError("output_dir is required when output=True")
        output_root = Path(output_dir).expanduser().resolve()
        output_root.mkdir(parents=True, exist_ok=True)
    else:
        output_root = None

    source_path: Path | None = None
    pdf_bytes: bytes | None = None

    if isinstance(pdf_input, (str, Path)):
        source_path = Path(pdf_input).expanduser().resolve()
        if not source_path.is_file():
            raise FileNotFoundError(f"PDF file not found: {source_path}")
        display_name = source_name or source_path.name
        stem = Path(display_name).stem

    elif isinstance(pdf_input, io.BytesIO):
        pdf_bytes = pdf_input.getvalue()
        display_name = source_name or "document.pdf"
        stem = Path(display_name).stem

    elif isinstance(pdf_input, (bytes, bytearray, memoryview)):
        pdf_bytes = bytes(pdf_input)
        display_name = source_name or "document.pdf"
        stem = Path(display_name).stem

    else:
        raise TypeError(
            "pdf_input must be a path, bytes, bytearray, memoryview or io.BytesIO"
        )

    if pdf_bytes is not None and not pdf_bytes:
        raise ValueError("The input PDF is empty")

    from marker.config.parser import ConfigParser
    from marker.converters.pdf import PdfConverter
    from marker.renderers.json import JSONRenderer
    from marker.renderers.markdown import MarkdownRenderer

    config: dict[str, Any] = {
        "mode": "fast",
        "disable_ocr": False,
        "output_format": "json",
        "paginate_output": True,
        "debug": False,
    }

    if min_recon_score is not None:
        config["min_recon_score"] = min_recon_score

    if config_overrides:
        config.update(config_overrides)

    parser = ConfigParser(config)

    converter = PdfConverter(
        config=parser.generate_config_dict(),
        artifact_dict=artifact_dict,
        processor_list=parser.get_processors(),
        renderer=parser.get_renderer(),
        llm_service=parser.get_llm_service(),
    )

    def build_and_render(marker_path: str):
        document = converter.build_document(marker_path)
        json_renderer = converter.resolve_dependencies(JSONRenderer)
        markdown_renderer = converter.resolve_dependencies(MarkdownRenderer)
        rendered_json = json_renderer(document)
        rendered_markdown = markdown_renderer(document)
        return rendered_json, rendered_markdown

    LOGGER.info("Building Marker document: %s", display_name)

    if source_path is not None:
        rendered_json, rendered_markdown = build_and_render(str(source_path))
    else:
        # The temporary file is owned by Marker and removed immediately after
        # JSON and Markdown rendering is complete.
        with _marker_pdf_path(converter, pdf_bytes or b"") as marker_temp_path:
            rendered_json, rendered_markdown = build_and_render(marker_temp_path)

    marker_data = rendered_json.model_dump(mode="json")
    markdown = rendered_markdown.markdown

    # Convert image objects to bytes in memory. No assets directory is created
    # unless output=True.
    markdown_image_paths, assets = _collect_markdown_images(
        rendered_markdown.images
    )

    for original_name, safe_name in markdown_image_paths.items():
        if original_name != safe_name:
            markdown = markdown.replace(original_name, safe_name)

    # PyMuPDF audit and image recovery operate on the same source bytes/path.
    merge_input: str | Path | bytes
    if source_path is not None:
        merge_input = source_path
    else:
        merge_input = pdf_bytes or b""

    merged_data, audit, recovered = merge_missing_raster_images(
        marker_data,
        merge_input,
        output_dir=output_root,
        output=False,  # assets are collected in memory below, written once later
        asset_store=assets,
        pdf_label=display_name,
        min_coverage=min_coverage,
        min_iou=min_iou,
    )

    markdown = _patch_markdown_with_recovered_images(
        markdown,
        recovered,
    )

    marker_json_path: Path | None = None
    merged_json_path: Path | None = None
    markdown_path: Path | None = None
    audit_path: Path | None = None

    if output and output_root is not None:
        marker_json_path = output_root / f"{stem}.marker.json"
        merged_json_path = output_root / f"{stem}.merged.json"
        markdown_path = output_root / f"{stem}.md"
        audit_path = output_root / f"{stem}.audit.json"

        marker_json_path.write_text(
            json.dumps(marker_data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        merged_json_path.write_text(
            json.dumps(merged_data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        markdown_path.write_text(
            markdown,
            encoding="utf-8",
        )
        audit_path.write_text(
            json.dumps(audit, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        _write_assets(assets, output_root)

    return {
        # In-memory pipeline payload: use these values in the next stage.
        "markdown_text": markdown,
        "marker_json_data": marker_data,
        "merged_json_data": merged_data,
        "assets": assets,
        "report": audit,
        "recovered_images": recovered,

        # Backward-compatible path keys. They are None when output=False.
        "marker_json": marker_json_path,
        "merged_json": merged_json_path,
        "markdown": markdown_path,
        "audit": audit_path,
        "marker_json_path": marker_json_path,
        "merged_json_path": merged_json_path,
        "markdown_path": markdown_path,
        "audit_path": audit_path,
        "output_enabled": bool(output),
    }


if __name__ == "__main__":
    raise SystemExit(
        "Import extract_pdf() from this module and pass your initialized Marker artifact_dict."
    )
