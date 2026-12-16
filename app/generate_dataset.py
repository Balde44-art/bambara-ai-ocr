from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import csv
import random
import unicodedata

random.seed(42)

OUTPUT_DIR = Path("data/datasets/synthetic/images")
TEXT_FILE = Path("data/datasets/synthetic/texts.txt")
CSV_FILE = Path("data/datasets/synthetic/metadata.csv")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FONTS = [
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]

VARIANTS_PER_TEXT = 20

# Nettoyer les anciennes images générées
for old_image in OUTPUT_DIR.glob("bam_*.png"):
    old_image.unlink()

texts = [
    unicodedata.normalize("NFC", line.strip())
    for line in TEXT_FILE.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

records = []

for image_number, text in enumerate(texts):
    for variant in range(VARIANTS_PER_TEXT):
        font_path = random.choice(FONTS)
        font_size = random.randint(28, 44)
        font = ImageFont.truetype(font_path, font_size)

        temporary = Image.new("RGB", (10, 10), "white")
        draw = ImageDraw.Draw(temporary)

        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]

        padding = 25
        width = max(200, text_width + 2 * padding)
        height = text_height + 2 * padding

        image = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(image)

        draw.text(
            (padding - bbox[0], padding - bbox[1]),
            text,
            font=font,
            fill="black"
        )

        filename = f"bam_{image_number * VARIANTS_PER_TEXT + variant:05d}.png"
        image.save(OUTPUT_DIR / filename)

        records.append({
            "image": f"images/{filename}",
            "text": text,
        })

with CSV_FILE.open("w", encoding="utf-8", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=["image", "text"])
    writer.writeheader()
    writer.writerows(records)

print("Textes sources :", len(texts))
print("Images générées :", len(records))
print("Annotations :", CSV_FILE)
