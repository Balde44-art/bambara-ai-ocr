from pathlib import Path
import csv
import random

from PIL import Image, ImageDraw, ImageFont

random.seed(42)

# Chemins
CORPUS = Path("../robotsmali-datasets/bayelemabaga/train/train.bam")
OUTPUT = Path("outputs/samples")
OUTPUT.mkdir(parents=True, exist_ok=True)

# Polices et proportions
FONTS = [
    ("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf", 50),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 25),
    ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", 15),
    ("/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf", 10),
]

# Charger les phrases
lines = CORPUS.read_text(encoding="utf-8").splitlines()

# Éviter les lignes vides, trop longues et contenant des balises
lines = [
    line for line in lines
    if 10 <= len(line) <= 100
    and "\t" not in line
    and "<" not in line
    and ">" not in line
]

samples = random.sample(lines, 20)

# Préparer les polices
fonts = [
    (ImageFont.truetype(path, 48), weight)
    for path, weight in FONTS
]

def choose_font():
    selected = random.choices(
        fonts,
        weights=[weight for _, weight in fonts],
        k=1
    )
    return selected[0][0]

metadata = []

for index, text in enumerate(samples, start=1):
    font = choose_font()

    # Rendu haute résolution pour améliorer l'antialiasing
    scale = 2
    high_font = ImageFont.truetype(
        font.path,
        random.randint(44, 56)
    )

    temporary = Image.new("L", (10, 10), 255)
    draw = ImageDraw.Draw(temporary)

    bbox = draw.textbbox((0, 0), text, font=high_font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]

    margin = 20
    width = text_width + 2 * margin
    height = max(96, text_height + 2 * margin)

    background = random.randint(245, 255)
    ink = random.randint(0, 35)

    image = Image.new("L", (width, height), background)
    draw = ImageDraw.Draw(image)

    x = margin - bbox[0]
    y = (height - text_height) // 2 - bbox[1]

    draw.text((x, y), text, font=high_font, fill=ink)

    # Réduction à une hauteur de 48 pixels
    final_width = round(width / 2)
    image = image.resize(
        (final_width, 48),
        Image.Resampling.LANCZOS
    )

    filename = f"sample_{index:03d}.png"
    image.save(OUTPUT / filename)

    metadata.append([filename, text])

# Enregistrer les transcriptions exactes
with open(OUTPUT / "labels.csv", "w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["image", "text"])
    writer.writerows(metadata)

print(f"{len(metadata)} images générées dans {OUTPUT}")
print("Transcriptions enregistrées dans labels.csv")
