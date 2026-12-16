from pathlib import Path
import json
import unicodedata

TEXT_FILE = Path("data/datasets/synthetic/texts.txt")
ALPHABET_FILE = Path("data/datasets/alphabet/bambara_alphabet.txt")
OUTPUT_FILE = Path("data/datasets/synthetic/charset.json")

characters = set()

# Charger les textes d'entraînement et l'alphabet de référence
for path in [TEXT_FILE, ALPHABET_FILE]:
    content = unicodedata.normalize(
        "NFC",
        path.read_text(encoding="utf-8")
    )

    for char in content:
        if not char.isspace():
            characters.add(char)

# L'espace est également un caractère à reconnaître
characters.add(" ")

characters = sorted(characters)

charset = {
    "blank": 0,
    "characters": {
        char: index + 1
        for index, char in enumerate(characters)
    }
}

OUTPUT_FILE.write_text(
    json.dumps(charset, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("Nombre de caractères :", len(characters))
print("Vocabulaire :", "".join(characters))
print("Fichier créé :", OUTPUT_FILE)
