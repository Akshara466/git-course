from paddleocr import PaddleOCR
from PIL import Image, ImageDraw, ImageFont
import csv

# Paths
image_path = r"C:\Users\aksha\Downloads\python\images\test_image.png"
output_image_path = r"C:\Users\aksha\Downloads\python\annotated.jpeg"
output_csv_path = r"C:\Users\aksha\Downloads\python\ocr_results.csv"

# Initialize PaddleOCR
ocr = PaddleOCR(lang="en")  # English

# Predict
result = ocr.predict(image_path)

# Check the structure
print(result)  # <-- Inspect this in the console first

# Open image
img = Image.open(image_path)
draw = ImageDraw.Draw(img)

# Optional font
try:
    font = ImageFont.truetype("arial.ttf", 18)
except:
    font = ImageFont.load_default()

# Draw boxes and text safely
for line in result:
    # Each line is usually a dict with keys: 'det_box', 'rec_text', 'rec_score'
    box = line.get("det_box") or line.get("bbox")  # try both
    text = line.get("rec_text") or line.get("text") or ""
    confidence = line.get("rec_score") or line.get("score") or 0.0
    
    if box:
        draw.polygon([tuple(point) for point in box], outline="red")
        draw.text((box[0][0], box[0][1]-20), f"{text} ({confidence:.2f})", fill="red", font=font)

# Save annotated image
img.save(output_image_path)
print(f"Annotated image saved to: {output_image_path}")

# Save CSV file
with open(output_csv_path, mode='w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(["Text", "Confidence", "Box"])
    for line in result:
        box = line.get("det_box") or line.get("bbox")
        text = line.get("rec_text") or line.get("text") or ""
        confidence = line.get("rec_score") or line.get("score") or 0.0
        writer.writerow([text, confidence, box])

print(f"OCR results saved to CSV: {output_csv_path}")
