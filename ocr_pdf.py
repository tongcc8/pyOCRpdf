#!/usr/bin/env python3
"""pyOCRpdf - OCR a scanned PDF into plain text and a searchable PDF.

Pipeline:
    PDF page -> image (PyMuPDF) -> optional preprocessing (OpenCV)
             -> Tesseract CLI (text + single-page searchable PDF)
             -> merged outputs

Requirements:
    - Tesseract installed (e.g. `brew install tesseract tesseract-lang`)
    - pip packages: pymupdf, opencv-python-headless, numpy

Usage:
    python3 ocr_pdf.py "input.pdf"
    python3 ocr_pdf.py "input.pdf" --lang eng+chi_tra --dpi 300 --pages 1-3,5
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pymupdf


def check_tesseract(lang: str) -> None:
    """Make sure tesseract exists and the requested languages are installed."""
    exe = shutil.which("tesseract")
    if not exe:
        sys.exit("ERROR: tesseract not found. Install it with: brew install tesseract")
    out = subprocess.run([exe, "--list-langs"], capture_output=True, text=True)
    available = {line.strip() for line in out.stdout.splitlines()[1:] if line.strip()}
    missing = [code for code in lang.split("+") if code not in available]
    if missing:
        sys.exit(
            f"ERROR: tesseract language(s) not installed: {', '.join(missing)}\n"
            f"Available: {', '.join(sorted(available))}"
        )


def parse_pages(spec: str | None, page_count: int) -> list[int]:
    """Parse '1-3,5' (1-based) into a sorted list of 0-based page indexes."""
    if not spec:
        return list(range(page_count))
    pages: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            start_i = int(start) if start else 1
            end_i = int(end) if end else page_count
            pages.update(range(start_i, end_i + 1))
        else:
            pages.add(int(part))
    invalid = [p for p in pages if p < 1 or p > page_count]
    if invalid:
        sys.exit(f"ERROR: page(s) out of range 1-{page_count}: {sorted(invalid)}")
    return sorted(p - 1 for p in pages)


def render_page(page: pymupdf.Page, dpi: int, preprocess: bool) -> np.ndarray:
    """Render a PDF page to a grayscale numpy image (optionally cleaned up)."""
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    if preprocess:
        # Mild denoise + contrast stretch; keeps grey levels (Tesseract binarises itself).
        img = cv2.fastNlMeansDenoising(img, None, h=7)
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    return img


def run_tesseract(image_path: Path, out_base: Path, lang: str, psm: int, dpi: int) -> None:
    """Run tesseract producing <out_base>.txt and <out_base>.pdf."""
    cmd = [
        "tesseract", str(image_path), str(out_base),
        "-l", lang, "--psm", str(psm), "--dpi", str(dpi),
        "txt", "pdf",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"tesseract failed on {image_path.name}: {result.stderr.strip()}")


def ocr_pdf(
    input_pdf: Path,
    output_dir: Path,
    lang: str = "eng",
    dpi: int = 300,
    psm: int = 3,
    pages: str | None = None,
    preprocess: bool = True,
) -> tuple[Path, Path]:
    """OCR `input_pdf`; return (text_path, searchable_pdf_path)."""
    check_tesseract(lang)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = input_pdf.stem
    txt_path = output_dir / f"{stem}_ocr.txt"
    pdf_path = output_dir / f"{stem}_ocr.pdf"

    src = pymupdf.open(input_pdf)
    page_indexes = parse_pages(pages, src.page_count)
    print(f"Input : {input_pdf.name} ({src.page_count} pages, OCR on {len(page_indexes)})")
    print(f"Lang  : {lang} | DPI: {dpi} | PSM: {psm} | preprocess: {preprocess}")

    merged = pymupdf.open()
    text_chunks: list[str] = []
    start = time.time()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for n, idx in enumerate(page_indexes, 1):
            t0 = time.time()
            img = render_page(src[idx], dpi, preprocess)
            img_path = tmp_dir / f"page_{idx + 1:04d}.jpg"
            cv2.imwrite(str(img_path), img, [cv2.IMWRITE_JPEG_QUALITY, 80])

            out_base = tmp_dir / f"page_{idx + 1:04d}"
            run_tesseract(img_path, out_base, lang, psm, dpi)

            page_text = out_base.with_suffix(".txt").read_text(encoding="utf-8").strip()
            text_chunks.append(f"===== Page {idx + 1} =====\n{page_text}\n")

            with pymupdf.open(out_base.with_suffix(".pdf")) as page_pdf:
                merged.insert_pdf(page_pdf)

            print(f"  [{n}/{len(page_indexes)}] page {idx + 1}: "
                  f"{len(page_text)} chars in {time.time() - t0:.1f}s")

    txt_path.write_text("\n".join(text_chunks), encoding="utf-8")
    merged.save(pdf_path, garbage=3, deflate=True)
    merged.close()
    src.close()

    print(f"Done in {time.time() - start:.1f}s")
    print(f"Text : {txt_path}")
    print(f"PDF  : {pdf_path}")
    return txt_path, pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description="OCR a scanned PDF (Tesseract + PyMuPDF).")
    parser.add_argument("input", type=Path, help="Input PDF file")
    parser.add_argument("-o", "--output-dir", type=Path, default=None,
                        help="Output directory (default: <input dir>/output)")
    parser.add_argument("-l", "--lang", default="eng",
                        help="Tesseract language(s), e.g. eng or eng+chi_tra (default: eng)")
    parser.add_argument("--dpi", type=int, default=300, help="Render DPI (default: 300)")
    parser.add_argument("--psm", type=int, default=3,
                        help="Tesseract page segmentation mode (default: 3)")
    parser.add_argument("--pages", default=None,
                        help="Pages to OCR, 1-based, e.g. '1-3,5' (default: all)")
    parser.add_argument("--no-preprocess", action="store_true",
                        help="Disable OpenCV denoising")
    args = parser.parse_args()

    if not args.input.is_file():
        sys.exit(f"ERROR: file not found: {args.input}")

    output_dir = args.output_dir or args.input.resolve().parent / "output"
    ocr_pdf(
        args.input, output_dir,
        lang=args.lang, dpi=args.dpi, psm=args.psm,
        pages=args.pages, preprocess=not args.no_preprocess,
    )


if __name__ == "__main__":
    main()

