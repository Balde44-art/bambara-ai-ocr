from pathlib import Path
import csv
import random
from collections import defaultdict

BASE = Path("data/datasets/synthetic")
random.seed(42)

with (BASE / "metadata.csv").open(encoding="utf-8") as f:
    records = list(csv.DictReader(f))

groups = defaultdict(list)

for record in records:
    groups[record["text"]].append(record)

# Les caractères et graphèmes isolés doivent être dans train
sample_file = BASE / "character_samples.txt"
mandatory_train = set(
    line.strip()
    for line in sample_file.read_text(encoding="utf-8").splitlines()
    if line.strip()
)

train_groups = {
    text: images
    for text, images in groups.items()
    if text in mandatory_train
}

remaining_groups = {
    text: images
    for text, images in groups.items()
    if text not in mandatory_train
}

# Répartir les autres textes entre train et validation
remaining_texts = list(remaining_groups.keys())
random.shuffle(remaining_texts)

train_count = int(len(remaining_texts) * 0.5)

for text in remaining_texts[:train_count]:
    train_groups[text] = remaining_groups[text]

val_groups = {
    text: remaining_groups[text]
    for text in remaining_texts[train_count:]
}

train_records = [
    record
    for images in train_groups.values()
    for record in images
]

val_records = [
    record
    for images in val_groups.values()
    for record in images
]

for filename, dataset in [
    ("train.csv", train_records),
    ("val.csv", val_records),
]:
    with (BASE / filename).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "text"])
        writer.writeheader()
        writer.writerows(dataset)

print("Textes d'entraînement :", len(train_groups))
print("Textes de validation :", len(val_groups))
print("Images d'entraînement :", len(train_records))
print("Images de validation :", len(val_records))
