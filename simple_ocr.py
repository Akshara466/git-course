import os
import cv2
import json
import csv
from paddleocr import PaddleOCR
from PIL import Image, ImageDraw, ImageFont

# ================= PATH SETUP =================
BASE_DIR = r"C:\Users\aksha\Downloads\python"

IMAGE_PATH = os.path.join(BASE_DIR, "images", "test_image.png")
JSON_PATH = os.path.join(BASE_DIR, "expected_ui.json")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_IMAGE = os.path.join(OUTPUT_DIR, "annotated.png")
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "report.csv")
TEMP_IMAGE = os.path.join(OUTPUT_DIR, "preprocessed.png")

CONFIDENCE_THRESHOLD = 0.70

# ================= VALIDATION =================
if not os.path.exists(IMAGE_PATH):
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

if not os.path.exists(JSON_PATH):
    raise FileNotFoundError(f"JSON file not found: {JSON_PATH}")

# ================= LOAD EXPECTED TEXT =================
with open(JSON_PATH, "r", encoding="utf-8") as f:
    expected_data = json.load(f)

expected_texts = set(expected_data.values())

# ================= IMAGE PREPROCESSING =================
img_cv = cv2.imread(IMAGE_PATH)

if img_cv is None:
    raise ValueError("Failed to load image. Unsupported format or corrupted file.")

gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
gray = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
_, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)

cv2.imwrite(TEMP_IMAGE, thresh)

# ================= OCR =================
ocr = PaddleOCR(lang="en")
results = ocr.predict(TEMP_IMAGE)

# ================= DRAW SETUP =================
img = Image.open(IMAGE_PATH)
draw = ImageDraw.Draw(img)

try:
    font = ImageFont.truetype("arial.ttf", 16)
except:
    font = ImageFont.load_default()

report_rows = []

# ================= PROCESS RESULTS =================
for line in results:
    text = line.get("rec_text", "").strip()
    confidence = line.get("rec_score", 0.0)
    box = line.get("det_box")

    if not text or confidence < CONFIDENCE_THRESHOLD:
        continue

    status = "PASS" if text in expected_texts else "FAIL"
    color = "green" if status == "PASS" else "red"

    if box:
        draw.polygon([tuple(p) for p in box], outline=color, width=2)
        draw.text(
            (box[0][0], max(0, box[0][1] - 18)),
            f"{text} ({status})",
            fill=color,
            font=font
        )

    report_rows.append([text, f"{confidence:.2f}", status])

# ================= SAVE OUTPUTS =================
img.save(OUTPUT_IMAGE)

with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["Detected Text", "Confidence", "Status"])
    writer.writerows(report_rows)

print("✅ OCR UI Text Validation Completed Successfully")
print(f"📸 Annotated Image : {OUTPUT_IMAGE}")
print(f"📄 Report CSV     : {OUTPUT_CSV}")
