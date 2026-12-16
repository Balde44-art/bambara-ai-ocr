
from pathlib import Path
import csv
import json
import random

from PIL import Image, ImageDraw, ImageFont, ImageEnhance

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

CORPUS = ROOT.parent.parent / "robotsmali-datasets" / "bayelemabaga"
OUTPUT = ROOT / "data" / "datasets" / "bayelemabaga"
CHARSET_FILE = ROOT / "data" / "datasets" / "alphabet" / "charset.json"

SEED = 42
random.seed(SEED)

IMAGE_HEIGHT = 48
SUPER_SAMPLE = 2

MAX_LENGTH = 150

SAMPLE_COUNTS = {
    "train": 34056,
    "val": 4074,
    "test": 4590,
}
PARTITIONS = {
    "train": CORPUS / "train" / "train.bam",
    "val": CORPUS / "valid" / "dev.bam",
    "test": CORPUS / "test" / "test.bam",
}

FONT_CONFIG = [
    ("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf", 50),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 25),
    ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", 15),
    ("/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf", 10),
]

# ============================================================
# INITIALISATION
# ============================================================

for folder in ["images/train", "images/val", "images/test", "metadata"]:
    (OUTPUT / folder).mkdir(parents=True, exist_ok=True)

with CHARSET_FILE.open(encoding="utf-8") as f:
    charset = json.load(f)

known_chars = set(charset["char_to_id"])

fonts = []

for path, weight in FONT_CONFIG:
    font_path = Path(path)

    if not font_path.exists():
        print(f"Police ignorée : {path}")
        continue

    fonts.append((str(font_path), weight))

if not fonts:
    raise RuntimeError("Aucune police disponible.")

print("Polices disponibles :", len(fonts))
print("Caractères du charset :", len(known_chars))


# ============================================================
# CHARGEMENT ET NETTOYAGE
# ============================================================

def load_lines(path):
    lines = path.read_text(encoding="utf-8").splitlines()

    result = []

    for line in lines:
        line = line.replace("\u00a0", " ").replace("\t", " ").strip()

        if not line:
            continue

        result.append(line)

    return result


def prepare_partitions():
    prepared = {}
    excluded = []

    # Priorité aux partitions officielles :
    # une phrase présente dans plusieurs partitions
    # ne sera conservée que dans sa première partition.

    seen = set()

    for name, path in PARTITIONS.items():
        lines = load_lines(path)

        unique = []

        for line in lines:
            if line in seen:
                continue

            seen.add(line)

            missing = set(line) - known_chars

            if missing:
                excluded.append((name, line, "caracteres_inconnus"))
                continue

            if len(line) > MAX_LENGTH:
                excluded.append((name, line, "phrase_trop_longue"))
                continue

            unique.append(line)

        random.shuffle(unique)

        count = SAMPLE_COUNTS[name]

        if len(unique) < count:
            raise RuntimeError(
                f"{name}: seulement {len(unique)} phrases disponibles "
                f"pour {count} demandées."
            )

        prepared[name] = unique[:count]

        print(
            f"{name}: {len(prepared[name])} phrases sélectionnées "
            f"sur {len(unique)} disponibles."
        )

    return prepared, excluded


# ============================================================
# RENDU D'UNE IMAGE
# ============================================================

def render_text(text):
    font_path, _ = random.choices(
        fonts,
        weights=[weight for _, weight in fonts],
        k=1
    )[0]

    font_size = random.randint(44, 56) * SUPER_SAMPLE

    font = ImageFont.truetype(font_path, font_size)

    temporary = Image.new("L", (10, 10), 255)
    draw = ImageDraw.Draw(temporary)

    bbox = draw.textbbox((0, 0), text, font=font)

    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]

    margin = 20 * SUPER_SAMPLE

    width = text_width + 2 * margin
    height = max(
        IMAGE_HEIGHT * SUPER_SAMPLE,
        text_height + 2 * margin
    )

    background = random.randint(245, 255)
    ink = random.randint(0, 35)

    image = Image.new("L", (width, height), background)
    draw = ImageDraw.Draw(image)

    x = margin - bbox[0]
    y = (height - text_height) // 2 - bbox[1]

    draw.text((x, y), text, font=font, fill=ink)

    # Réduction proportionnelle à 48 pixels de hauteur.
    final_width = max(
        1,
        round(width * IMAGE_HEIGHT / height)
    )

    image = image.resize(
        (final_width, IMAGE_HEIGHT),
        Image.Resampling.LANCZOS
    )

    # Légère variation de contraste.
    if random.random() < 0.3:
        image = ImageEnhance.Contrast(image).enhance(
            random.uniform(0.9, 1.1)
        )

    return image


# ============================================================
# GENERATION
# ============================================================

def generate_partition(name, texts):
    image_dir = OUTPUT / "images" / name
    csv_path = OUTPUT / "metadata" / f"{name}.csv"

    records = []

    for index, text in enumerate(texts, start=1):
        image = render_text(text)

        filename = f"{name}_{index:05d}.png"
        image.save(image_dir / filename)

        records.append([
            f"images/{name}/{filename}",
            text
        ])

        if index % 1000 == 0:
            print(f"{name}: {index}/{len(texts)} images générées")

   

    # Enregistrer les transcriptions
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "text"])
        writer.writerows(records)

    print(f"{name}: terminé ({len(records)} images)")


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():
    partitions, excluded = prepare_partitions()

    for name, texts in partitions.items():
        if texts:
            generate_partition(name, texts)

    excluded_path = OUTPUT / "metadata" / "excluded.csv"

    with excluded_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["partition", "text", "reason"])
        writer.writerows(excluded)

    print("\n================================")
    print("GENERATION TERMINEE")
    print("================================")

    for name, texts in partitions.items():
        print(f"{name}: {len(texts)} images")

    print("Phrases exclues :", len(excluded))
    print("Dossier :", OUTPUT)


if __name__ == "__main__":
    main()
