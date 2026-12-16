import csv
import json
from pathlib import Path

BASE = Path("data/datasets/synthetic")

charset_data = json.loads(
    (BASE / "charset.json").read_text(encoding="utf-8")
)

all_characters = set(charset_data["characters"])

def read_texts(filename):
    with (BASE / filename).open(encoding="utf-8") as f:
        return [row["text"] for row in csv.DictReader(f)]

train_texts = read_texts("train.csv")
val_texts = read_texts("val.csv")

train_chars = set("".join(train_texts))
val_chars = set("".join(val_texts))

missing_train = all_characters - train_chars
missing_val = all_characters - val_chars

print("Caractères du vocabulaire :", len(all_characters))
print("Caractères dans train :", len(train_chars))
print("Caractères dans validation :", len(val_chars))

print("\nAbsents de l'entraînement :", sorted(missing_train))
print("Absents de la validation :", sorted(missing_val))

print("\nCouverture entraînement :",
      f"{len(train_chars & all_characters)}/{len(all_characters)}")

if missing_train:
    print("\nATTENTION : certains caractères ne sont pas appris.")
else:
    print("\nTous les caractères du vocabulaire sont présents dans train.")
