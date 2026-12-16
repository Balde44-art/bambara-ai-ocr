from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

FONTS = {
    "Noto Sans": "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "DejaVu Sans": "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "Liberation Sans": "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "Noto Serif": "/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf",
}

base = Path("../robotsmali-datasets/bayelemabaga")
corpus = (base / "train/train.bam").read_text(encoding="utf-8").splitlines()

samples = [
    "Ɛ ɛ Ɔ ɔ Ɲ ɲ Ŋ ŋ ʃ",
    "Bambara : N bɛ se ka kuma.",
    "I ka kɛnɛ wa ?",
    "À è é ò ó ù",
]

# Ajouter des phrases réelles contenant des caractères spécifiques
for char in ["ɛ", "ɔ", "ɲ", "ŋ", "ʃ"]:
    for line in corpus:
        if char in line and line not in samples:
            samples.append(line)
            break

samples = samples[:8]

font_size = 30
label_size = 20
left_margin = 220
top_margin = 25
row_height = 55
section_height = 35

width = 1800
height = top_margin + len(FONTS) * (
    section_height + len(samples) * row_height
) + 30

image = Image.new("RGB", (width, height), "white")
draw = ImageDraw.Draw(image)

label_font = ImageFont.truetype(
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", label_size
)

y = top_margin

for name, path in FONTS.items():
    font = ImageFont.truetype(path, font_size)

    draw.text((20, y), name, fill="black", font=label_font)
    y += section_height

    for sample in samples:
        draw.text((left_margin, y), sample, fill="black", font=font)
        y += row_height

    y += 15

output = Path("outputs/font_comparison.png")
output.parent.mkdir(parents=True, exist_ok=True)
image.save(output)

print("Planche créée :", output.resolve())
print("Polices testées :", len(FONTS))
print("Exemples affichés :", len(samples))
