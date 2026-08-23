"""Build the canonical panorama report from verified run evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from datetime import datetime
from pathlib import Path

from PIL import Image
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "results.json"
DEFAULT_EVIDENCE = ROOT / "docs" / "evidence" / "plaza-results.json"
DEFAULT_OUTPUT = ROOT / "docs" / "panorama-stitching-report.docx"
DEFAULT_PREVIEW = ROOT / "docs" / "assets" / "plaza-panorama.jpg"

INK = "172033"
MUTED = "536273"
ACCENT = "0F766E"
ACCENT_DARK = "134E4A"
ACCENT_PALE = "E6FFFA"
PANEL = "F3F6F8"
WHITE = "FFFFFF"
LINE = "CBD5E1"
BEST = "CCFBF1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def set_run_font(run, *, size=None, bold=None, color=None, name="Malgun Gothic"):
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color is not None:
        run.font.color.rgb = RGBColor.from_string(color)


def shade_cell(cell, fill: str):
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = tc_pr.find(qn("w:shd"))
    if shading is None:
        shading = OxmlElement("w:shd")
        tc_pr.append(shading)
    shading.set(qn("w:fill"), fill)


def set_cell_border(cell, color=LINE, size="6"):
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = f"w:{edge}"
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), size)
        element.set(qn("w:color"), color)


def set_cell_margins(cell, top=80, start=100, bottom=80, end=100):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def write_cell(cell, text, *, size=8.5, bold=False, color=INK, align=None):
    cell.text = ""
    paragraph = cell.paragraphs[0]
    if align is not None:
        paragraph.alignment = align
    paragraph.paragraph_format.space_after = Pt(0)
    run = paragraph.add_run(str(text))
    set_run_font(run, size=size, bold=bold, color=color)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    set_cell_margins(cell)
    set_cell_border(cell)


def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    label = paragraph.add_run("CV PORTFOLIO  •  ")
    set_run_font(label, size=8, color=MUTED)
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = " PAGE "
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run = paragraph.add_run()
    run._r.append(begin)
    run._r.append(instruction)
    run._r.append(end)
    set_run_font(run, size=8, color=MUTED)


def configure_document(document: Document):
    section = document.sections[0]
    section.page_width = Mm(210)
    section.page_height = Mm(297)
    section.top_margin = Mm(16)
    section.bottom_margin = Mm(16)
    section.left_margin = Mm(17)
    section.right_margin = Mm(17)
    section.header_distance = Mm(7)
    section.footer_distance = Mm(7)

    styles = document.styles
    normal = styles["Normal"]
    normal.font.name = "Malgun Gothic"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Malgun Gothic")
    normal.font.size = Pt(9.3)
    normal.font.color.rgb = RGBColor.from_string(INK)
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.12

    for style_name, size, color in (
        ("Title", 28, INK),
        ("Heading 1", 17, ACCENT_DARK),
        ("Heading 2", 12, ACCENT),
    ):
        style = styles[style_name]
        style.font.name = "Malgun Gothic"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Malgun Gothic")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.space_before = Pt(8 if style_name != "Title" else 0)
        style.paragraph_format.space_after = Pt(5)

    if "Code Block" not in styles:
        code_style = styles.add_style("Code Block", WD_STYLE_TYPE.PARAGRAPH)
        code_style.font.name = "Consolas"
        code_style._element.rPr.rFonts.set(qn("w:eastAsia"), "Malgun Gothic")
        code_style.font.size = Pt(8)
        code_style.font.color.rgb = RGBColor.from_string(INK)
        code_style.paragraph_format.left_indent = Mm(4)
        code_style.paragraph_format.right_indent = Mm(4)
        code_style.paragraph_format.space_before = Pt(3)
        code_style.paragraph_format.space_after = Pt(3)

    header = section.header.paragraphs[0]
    header.text = "MEMORY-BOUNDED PANORAMA STITCHING  /  TECHNICAL REPORT"
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    set_run_font(header.runs[0], size=7.5, bold=True, color=ACCENT)
    add_page_number(section.footer.paragraphs[0])


def add_bullet(document: Document, text: str):
    paragraph = document.add_paragraph(style="List Bullet")
    paragraph.paragraph_format.space_after = Pt(3)
    run = paragraph.add_run(text)
    set_run_font(run, size=9.1, color=INK)
    return paragraph


def add_callout(document: Document, title: str, text: str, *, fill=ACCENT_PALE):
    table = document.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = table.cell(0, 0)
    shade_cell(cell, fill)
    set_cell_border(cell, color=ACCENT, size="8")
    set_cell_margins(cell, top=140, start=180, bottom=140, end=180)
    paragraph = cell.paragraphs[0]
    paragraph.paragraph_format.space_after = Pt(2)
    title_run = paragraph.add_run(title + "\n")
    set_run_font(title_run, size=9, bold=True, color=ACCENT_DARK)
    text_run = paragraph.add_run(text)
    set_run_font(text_run, size=9, color=INK)
    document.add_paragraph().paragraph_format.space_after = Pt(0)


def validate_evidence(results: dict, evidence: dict, result_path: Path):
    best_mm = int(results["best_mm"])
    if best_mm != int(evidence["best"]["focal_mm"]):
        raise ValueError("results.json best_mm does not match the committed evidence")
    if sha256(result_path) != evidence["best"]["sha256"]:
        raise ValueError("result_panorama.jpg hash does not match committed evidence")

    for focal, measured in evidence["candidates"].items():
        current = results.get(focal)
        if current is None:
            raise ValueError(f"results.json is missing focal candidate {focal}")
        comparisons = {
            "score": measured["score"],
            "inliers": measured["inliers"],
            "fill": measured["fill_percent"],
            "area_retention": measured["area_retention_percent"],
            "width_retention": measured["width_retention_percent"],
        }
        for key, expected in comparisons.items():
            if abs(float(current[key]) - float(expected)) > 1e-6:
                raise ValueError(f"{focal}mm {key} differs from committed evidence")


def build_report(results_path: Path, evidence_path: Path, output_path: Path, preview_path: Path):
    results = json.loads(results_path.read_text(encoding="utf-8"))
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    result_path = ROOT / "result_panorama.jpg"
    input_paths = [ROOT / f"input_{index}.jpg" for index in range(1, 6)]

    required = [result_path, *input_paths]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing report inputs: " + ", ".join(missing))
    validate_evidence(results, evidence, result_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    preview_temp = preview_path.with_suffix(".tmp.jpg")
    shutil.copyfile(result_path, preview_temp)
    os.replace(preview_temp, preview_path)

    best_mm = int(results["best_mm"])
    best = results[str(best_mm)]
    with Image.open(result_path) as image:
        result_width, result_height = image.size

    document = Document()
    configure_document(document)
    document.core_properties.title = "Memory-Bounded Panorama Stitching"
    document.core_properties.subject = "Computer Vision panorama stitching implementation and evidence"
    document.core_properties.author = "정현수"
    document.core_properties.last_modified_by = "Codex"
    document.core_properties.keywords = "computer vision, panorama, SIFT, RANSAC, OpenCV"
    document.core_properties.created = datetime(2026, 8, 23, 10, 40)
    document.core_properties.modified = datetime(2026, 8, 23, 10, 40)

    # Page 1 — answer-first cover
    banner = document.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = banner.cell(0, 0)
    shade_cell(cell, ACCENT_DARK)
    set_cell_border(cell, color=ACCENT_DARK, size="0")
    set_cell_margins(cell, top=260, start=260, bottom=260, end=260)
    paragraph = cell.paragraphs[0]
    kicker = paragraph.add_run("COMPUTER VISION  •  REPRODUCIBLE PROJECT REPORT\n")
    set_run_font(kicker, size=8.5, bold=True, color="99F6E4")
    title = paragraph.add_run("Memory-Bounded\nPanorama Stitching")
    set_run_font(title, size=25, bold=True, color=WHITE)

    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_before = Pt(8)
    subtitle.paragraph_format.space_after = Pt(2)
    run = subtitle.add_run("원통 투영 · SIFT/RANSAC · 6-band blending · content-retention scoring")
    set_run_font(run, size=10.5, bold=True, color=ACCENT)

    meta = document.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta.paragraph_format.space_after = Pt(8)
    run = meta.add_run("컴퓨터비전  |  202315055 정현수  |  검증일 2026-08-23")
    set_run_font(run, size=8.5, color=MUTED)

    metrics = document.add_table(rows=1, cols=3)
    metrics.alignment = WD_TABLE_ALIGNMENT.CENTER
    labels = (
        ("BEST FOCAL", f"{best_mm} mm"),
        ("OUTPUT", f"{result_width:,} × {result_height:,}"),
        ("VALID FILL", f"{best['fill']:.2f}%"),
    )
    for index, (label, value) in enumerate(labels):
        metric_cell = metrics.cell(0, index)
        shade_cell(metric_cell, PANEL)
        set_cell_border(metric_cell, color=LINE)
        set_cell_margins(metric_cell, top=120, start=110, bottom=120, end=110)
        metric_paragraph = metric_cell.paragraphs[0]
        metric_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        label_run = metric_paragraph.add_run(label + "\n")
        set_run_font(label_run, size=7.5, bold=True, color=MUTED)
        value_run = metric_paragraph.add_run(value)
        set_run_font(value_run, size=14, bold=True, color=ACCENT_DARK)

    picture = document.add_paragraph()
    picture.alignment = WD_ALIGN_PARAGRAPH.CENTER
    picture.paragraph_format.space_before = Pt(8)
    picture.paragraph_format.space_after = Pt(2)
    picture.add_run().add_picture(str(result_path), width=Mm(175))
    caption = document.add_paragraph()
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.paragraph_format.space_after = Pt(7)
    run = caption.add_run(
        f"Figure 1. 자동 선택된 {best_mm}mm 파노라마 — score {best['score']:.4f}, "
        f"width retention {best['width_retention']:.2f}%"
    )
    set_run_font(run, size=8, color=MUTED)

    add_callout(
        document,
        "결론 먼저",
        "28mm는 24mm보다 장면의 가로 범위를 더 많이 보존하고, 35mm보다 검은 경계와 기하 왜곡이 작았다. "
        "무제한 inlier 점수를 0~1 포화 점수로 고치고 crop 보존율을 반영한 뒤, 정량 선택과 육안 비교가 같은 결론을 냈다.",
    )

    document.add_page_break()

    # Page 2 — method
    document.add_heading("1. 문제 정의와 파이프라인", level=1)
    paragraph = document.add_paragraph(
        "좌→우 순서로 촬영한 실사진 5장을 하나의 wide-FOV 영상으로 합성한다. 품질뿐 아니라 대형 float canvas의 "
        "피크 메모리, 검은 곡선 경계, 과도한 crop을 함께 제어하는 것을 구현 목표로 삼았다."
    )
    paragraph.paragraph_format.space_after = Pt(6)

    steps = (
        ("A", "Load", "1280×960 × 5"),
        ("B", "Warp", "cylindrical + vignette"),
        ("C", "Match", "SIFT + ratio + cross-check"),
        ("D", "Fit", "RANSAC + guarded fallback"),
        ("E", "Chain", "center-reference canvas"),
        ("F", "Blend", "10M guard + 6 bands"),
        ("G", "Crop", "LIR + retention guard"),
        ("H", "Select", "bounded score"),
    )
    pipeline = document.add_table(rows=2, cols=4)
    pipeline.alignment = WD_TABLE_ALIGNMENT.CENTER
    for index, (letter, label, detail) in enumerate(steps):
        row, column = divmod(index, 4)
        pipe_cell = pipeline.cell(row, column)
        shade_cell(pipe_cell, ACCENT_PALE if row == 0 else PANEL)
        set_cell_border(pipe_cell)
        set_cell_margins(pipe_cell, top=100, start=90, bottom=100, end=90)
        pipe_paragraph = pipe_cell.paragraphs[0]
        pipe_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = pipe_paragraph.add_run(f"{letter}  {label}\n")
        set_run_font(run, size=8.5, bold=True, color=ACCENT_DARK)
        run = pipe_paragraph.add_run(detail)
        set_run_font(run, size=7.2, color=MUTED)

    document.add_heading("2. 입력 데이터", level=1)
    input_table = document.add_table(rows=1, cols=5)
    input_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for index, path in enumerate(input_paths, start=1):
        input_cell = input_table.cell(0, index - 1)
        set_cell_border(input_cell, color=WHITE, size="0")
        set_cell_margins(input_cell, top=20, start=20, bottom=20, end=20)
        input_paragraph = input_cell.paragraphs[0]
        input_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        input_paragraph.add_run().add_picture(str(path), width=Mm(33))
        caption_run = input_paragraph.add_run(f"\ninput {index}")
        set_run_font(caption_run, size=7, color=MUTED)

    document.add_heading("3. 구현 결정", level=1)
    decisions = (
        ("Memory", "캔버스 10,000,000px 초과 후보를 blend 전에 거부하고 pyramid buffer를 in-place 재사용"),
        ("Matching", "CLAHE는 SIFT용으로만 사용; similarity를 우선하고 근거가 충분할 때만 affine/homography 적용"),
        ("Exposure", "LAB histogram matching 뒤 BGR 채널별 gain compensation; 색상 후처리 기본 OFF"),
        ("Crop", "threshold 10 + 15×15 close + LIR; 면적 55%·높이 60% 보존 조건"),
        ("Selection", "inlier·fill·sharpness·geometry·면적/가로 보존율을 0~1 범위에서 가중 합산"),
    )
    decision_table = document.add_table(rows=len(decisions), cols=2)
    decision_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for row_index, (topic, detail) in enumerate(decisions):
        topic_cell, detail_cell = decision_table.rows[row_index].cells
        shade_cell(topic_cell, ACCENT_PALE)
        write_cell(topic_cell, topic, size=8.2, bold=True, color=ACCENT_DARK)
        write_cell(detail_cell, detail, size=8.1)

    document.add_page_break()

    # Page 3 — evidence and limitations
    document.add_heading("4. 정량 결과", level=1)
    table = document.add_table(rows=1, cols=7)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers = ("f", "Output", "Score", "Inliers", "Fill", "Area", "Width")
    for index, header in enumerate(headers):
        cell = table.rows[0].cells[index]
        shade_cell(cell, ACCENT_DARK)
        write_cell(cell, header, size=7.8, bold=True, color=WHITE, align=WD_ALIGN_PARAGRAPH.CENTER)

    for focal in sorted(int(key) for key in results if key.isdigit()):
        value = results[str(focal)]
        image_path = ROOT / f"result_f{focal}.jpg"
        with Image.open(image_path) as image:
            width, height = image.size
        row = table.add_row()
        row_values = (
            f"{focal}mm" + (" ★" if value["best"] else ""),
            f"{width:,}×{height:,}",
            f"{value['score']:.4f}",
            f"{value['inliers']:,}",
            f"{value['fill']:.2f}%",
            f"{value['area_retention']:.2f}%",
            f"{value['width_retention']:.2f}%",
        )
        for index, item in enumerate(row_values):
            cell = row.cells[index]
            if value["best"]:
                shade_cell(cell, BEST)
            write_cell(
                cell,
                item,
                size=7.7,
                bold=value["best"],
                color=ACCENT_DARK if value["best"] else INK,
                align=WD_ALIGN_PARAGRAPH.CENTER,
            )

    document.add_heading("5. 결과 해석", level=1)
    add_bullet(document, "24mm — geometric consistency 0.827로 가장 안정적이지만, crop 뒤 가로 보존율이 69.56%로 낮아 장면 폭을 많이 잃었다.")
    add_bullet(document, "28mm — fill 99.89%, 면적 보존 59.46%, 가로 보존 86.46%의 균형으로 최고 점수 0.7765를 얻었다.")
    add_bullet(document, "35mm — 가로 보존은 92.99%지만 geometric consistency가 0이고 fill이 96.81%라 곡선 검은 경계와 왜곡이 결과에 남았다.")

    document.add_heading("6. 재현 및 검증", level=1)
    code = document.add_paragraph(style="Code Block")
    code_run = code.add_run(
        "python -m pip install -r requirements.txt\n"
        "python panorama_stitcher.py\n"
        "python -m unittest -v test_panorama_memory.py"
    )
    set_run_font(code_run, size=8, color=INK, name="Consolas")
    add_bullet(document, "전체 파이프라인 실행: 57.2초, 회귀 테스트 7/7 통과")
    add_bullet(document, "구현 기준 commit: 488411f / 입력 데이터 commit: 01cedbc")
    add_bullet(document, "후보별 원시 값과 SHA-256은 docs/evidence/plaza-results.json에 고정")

    document.add_heading("7. 한계와 다음 단계", level=1)
    add_bullet(document, "28mm 결과도 fill 99.89%이므로 가장자리의 모든 어두운 픽셀을 제거했다고 단정하지 않는다.")
    add_bullet(document, "움직이는 나뭇잎·사람과 큰 시차에서는 multiband blend만으로 ghosting을 보장해 제거할 수 없다.")
    add_bullet(document, "현재 점수는 단일 샘플군에 맞춘 휴리스틱이다. 다음 단계는 reprojection error와 다양한 장면 benchmark 추가다.")

    add_callout(
        document,
        "최종 판단",
        "메모리 안전 구현을 유지하면서 score overflow와 crop 과손실을 바로잡았다. 결과적으로 과제판의 깔끔한 28mm 시각 결과를 재현하면서도, 테스트·CI·증거 파일과 일치하는 포트폴리오 형태로 정리했다.",
        fill=PANEL,
    )

    temp_output = output_path.with_suffix(".tmp.docx")
    document.save(temp_output)
    os.replace(temp_output, output_path)
    print(f"Wrote {output_path}")
    print(f"Wrote {preview_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--preview", type=Path, default=DEFAULT_PREVIEW)
    args = parser.parse_args()
    build_report(
        args.results.resolve(),
        args.evidence.resolve(),
        args.output.resolve(),
        args.preview.resolve(),
    )


if __name__ == "__main__":
    main()
