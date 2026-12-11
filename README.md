# pyOCRpdf
# git setup 20261211
#
OCR a scanned PDF into a plain-text file and a searchable PDF, using
[Tesseract](https://github.com/tesseract-ocr/tesseract), PyMuPDF and OpenCV.

## Setup

```bash
brew install tesseract tesseract-lang     # Tesseract engine + language packs
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python ocr_pdf.py "input.pdf"                          # all pages, English
python ocr_pdf.py input.pdf --pages 1-3,5              # selected pages
python ocr_pdf.py input.pdf --lang eng+chi_tra         # multiple languages
python ocr_pdf.py input.pdf --dpi 400 --psm 6 -o out   # tune quality / layout
python ocr_pdf.py input.pdf --no-preprocess            # skip OpenCV denoising
```

Outputs (default folder `output/` next to the input):

- `<name>_ocr.txt` - extracted text, one `===== Page N =====` section per page
- `<name>_ocr.pdf` - searchable PDF (original look + invisible text layer)

## Notes

- Input PDFs and `output/` are git-ignored (large / copyrighted material).
- Accuracy on tables, handwriting and graphics is limited by Tesseract.
