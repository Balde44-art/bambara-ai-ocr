import csv
import json
from pathlib import Path

import numpy as np
import paddle
from PIL import Image


BASE = Path("data/datasets/synthetic")
IMAGE_HEIGHT = 48
WIDTH_REDUCTION = 4

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHARSET_FILE = PROJECT_ROOT / "data/datasets/alphabet/charset.json"


class BambaraOCRDataset(paddle.io.Dataset):
    def __init__(self, csv_file, charset_file):
        super().__init__()

        self.csv_file = Path(csv_file)
        self.base = self.csv_file.parent.parent

        # Charger les données
        with self.csv_file.open(encoding="utf-8") as f:
            self.records = list(csv.DictReader(f))

        # Normaliser les séparateurs
        for record in self.records:
            record["text"] = (
                record["text"]
                .replace("\u00a0", " ")
                .replace("\t", " ")
            )

        # Charger le nouvel alphabet
        with open(charset_file, encoding="utf-8") as f:
            charset_data = json.load(f)

        self.char_to_id = charset_data["char_to_id"]
        self.blank_id = charset_data["blank_id"]
        self.num_classes = charset_data["num_classes"]

        # Vérifier les caractères
        for record in self.records:
            for char in record["text"]:
                if char not in self.char_to_id:
                    raise ValueError(
                        f"Caractère absent : {repr(char)}"
                    )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        image_path = self.base / record["image"]
        text = record["text"]

        image = Image.open(image_path).convert("L")

        original_width, original_height = image.size

        new_width = max(
            1,
            round(original_width * IMAGE_HEIGHT / original_height)
        )

        image = image.resize(
            (new_width, IMAGE_HEIGHT),
            Image.Resampling.LANCZOS
        )

        image = np.asarray(image, dtype=np.float32)
        image = image / 127.5 - 1.0
        image = np.expand_dims(image, axis=0)

        label = [self.char_to_id[char] for char in text]

        return image, label, text


def collate_fn(batch):

    images, labels, texts = zip(*batch)

    max_width = max(image.shape[2] for image in images)
    max_label_length = max(len(label) for label in labels)

    batch_images = np.ones(
        (len(images), 1, IMAGE_HEIGHT, max_width),
        dtype=np.float32
    )

    batch_labels = np.zeros(
        (len(labels), max_label_length),
        dtype=np.int32
    )

    label_lengths = []
    input_lengths = []

    for i, (image, label) in enumerate(zip(images, labels)):

        width = image.shape[2]

        batch_images[i, :, :, :width] = image

        batch_labels[i, :len(label)] = label

        label_lengths.append(len(label))

        # Deux réductions de largeur par facteur 2 dans le CNN
        input_lengths.append(width // WIDTH_REDUCTION)

    return (
        paddle.to_tensor(batch_images),
        paddle.to_tensor(batch_labels),
        paddle.to_tensor(input_lengths, dtype="int64"),
        paddle.to_tensor(label_lengths, dtype="int64"),
        list(texts)
    )


def create_dataloader(csv_file, batch_size=8, shuffle=False):

    dataset = BambaraOCRDataset(
        csv_file=csv_file,
        charset_file=CHARSET_FILE
    )

    return paddle.io.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        collate_fn=collate_fn,
        drop_last=False
    )
