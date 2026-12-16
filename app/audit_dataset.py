from pathlib import Path
import csv
import json
import unicodedata

BASE = Path("data/datasets/synthetic")

with (BASE / "metadata.csv").open(encoding="utf-8") as f:
    records = list(csv.DictReader(f))

charset_data = json.loads(
    (BASE / "charset.json").read_text(encoding="utf-8")
)

charset = set(charset_data["characters"])

missing_images = []
unknown_characters = set()
non_normalized = []

for record in records:
    image_path = BASE / record["image"]

    if not image_path.exists():
        missing_images.append(str(image_path))

    text = record["text"]

    if text != unicodedata.normalize("NFC", text):
        non_normalized.append(text)

    unknown_characters.update(set(text) - charset)

print("Nombre d'annotations :", len(records))
print("Images manquantes :", len(missing_images))
print("Caractères inconnus :", repr(sorted(unknown_characters)))
print("Textes non normalisés NFC :", len(non_normalized))

if missing_images:
    print("Exemples d'images manquantes :", missing_images[:5])

if non_normalized:
    print("Exemples de textes non normalisés :", non_normalized[:5])
