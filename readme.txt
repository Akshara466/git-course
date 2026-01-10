# Text Detection and Extraction using PaddleOCR

This project performs OCR on UI screenshots and documents using PaddleOCR.
It extracts text, draws bounding boxes, and exports OCR results with confidence
scores to a CSV file.

## Features
- Image preprocessing using OpenCV
- Text detection and recognition using PaddleOCR
- Annotated output image
- CSV export with confidence scores

## Use Cases
- UI text validation
- Document digitization
- Reducing manual data entry

## How to Run
1. Install dependencies:
   pip install paddleocr opencv-python pillow

2. Update image path in `simple_ocr.py`

3. Run:
   python simple_ocr.py
