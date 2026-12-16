import argparse
import json
from pathlib import Path

import numpy as np
import paddle
from PIL import Image

from model import load_model


IMAGE_HEIGHT = 48
WIDTH_REDUCTION = 4

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHARSET_FILE = PROJECT_ROOT / "data/datasets/alphabet/charset.json"
MODEL_FILE = Path("models/bambara_crnn/best_model.pdparams")


def load_charset():
    with CHARSET_FILE.open(encoding="utf-8") as f:
        data = json.load(f)

    char_to_id = data["char_to_id"]
    id_to_char = {
        int(index): char
        for char, index in char_to_id.items()
    }
    
    return id_to_char, data["blank_id"]


def preprocess_image(image_path):
    image = Image.open(image_path).convert("L")

    original_width, original_height = image.size

    new_width = max(
        4,
        round(original_width * IMAGE_HEIGHT / original_height)
    )

    image = image.resize(
        (new_width, IMAGE_HEIGHT),
        Image.Resampling.LANCZOS
    )

    image = np.asarray(image, dtype=np.float32)
    image = image / 127.5 - 1.0
    image = np.expand_dims(image, axis=(0, 1))

    return paddle.to_tensor(image), new_width


def ctc_decode(predictions, id_to_char, blank_id, input_length):
    result = []
    previous = blank_id

    for char_id in predictions[:input_length]:
        char_id = int(char_id)

        if char_id != blank_id and char_id != previous:
            result.append(id_to_char.get(char_id, ""))

        previous = char_id

    return "".join(result)


def predict(image_path):
    if not Path(image_path).is_file():
        raise FileNotFoundError(f"Image introuvable : {image_path}")

    if not MODEL_FILE.is_file():
        raise FileNotFoundError(f"Modèle introuvable : {MODEL_FILE}")

    id_to_char, blank_id = load_charset()

    model = load_model()
    state_dict = paddle.load(str(MODEL_FILE))
    model.set_state_dict(state_dict)
    model.eval()

    image, width = preprocess_image(image_path)

    with paddle.no_grad():
        logits = model(image)
        predictions = paddle.argmax(logits, axis=2).numpy()

    input_length = min(
        width // WIDTH_REDUCTION,
        predictions.shape[0]
    )

    text = ctc_decode(
        predictions[:, 0],
        id_to_char,
        blank_id,
        input_length
    )

    print("\nRésultat de la reconnaissance OCR")
    print("---------------------------------")
    print(f"Image : {image_path}")
    print(f"Texte reconnu : {text!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Reconnaissance OCR Bambara avec notre modèle CRNN"
    )

    parser.add_argument(
        "image",
        help="Chemin de l'image à reconnaître"
    )

    args = parser.parse_args()

    predict(args.image)
