from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import unicodedata
import math

CORPUS = Path("../robotsmali-datasets/bayelemabaga/train/train.bam")
OUTPUT = Path("outputs/character_audit.png")

FONTS = {
    "Noto Sans": "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "DejaVu Sans": "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "Liberation Sans": "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "Noto Serif": "/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf",
}

text = CORPUS.read_text(encoding="utf-8")
characters = sorted(set(text) - {" ", "\n", "\r", "\t"})

columns = 8
cell_width = 160
cell_height = 85
title_height = 55
section_height = title_height + math.ceil(len(characters) / columns) * cell_height

width = columns * cell_width
height = len(FONTS) * section_height + 20

image = Image.new("RGB", (width, height), "white")
draw = ImageDraw.Draw(image)

label_font = ImageFont.truetype(
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13
)
title_font = ImageFont.truetype(
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22
)

for font_index, (name, path) in enumerate(FONTS.items()):
    font = ImageFont.truetype(path, 42)
    section_y = font_index * section_height

    draw.text((10, section_y + 10), name, fill="black", font=title_font)

    for index, char in enumerate(characters):
        row = index // columns
        col = index % columns

        x = col * cell_width
        y = section_y + title_height + row * cell_height

        draw.rectangle(
            (x, y, x + cell_width - 1, y + cell_height - 1),
            outline="#cccccc"
        )

        category = unicodedata.category(char)

        # Les signes combinés sont affichés sur la lettre "a"
        display_char = "a" + char if category.startswith("M") else char

        draw.text(
            (x + 12, y + 5),
            display_char,
            fill="black",
            font=font
        )

        code = f"U+{ord(char):04X}"
        label = unicodedata.name(char, "NOM INCONNU")

        draw.text(
            (x + 8, y + 55),
            f"{code} | {label[:17]}",
            fill="black",
            font=label_font
        )

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
image.save(OUTPUT)

print("Caractères examinés :", len(characters))
print("Polices examinées :", len(FONTS))
print("Image créée :", OUTPUT.resolve())
