import csv
import json
from pathlib import Path

import paddle

from model import load_model
from data_loader import create_dataloader


# Configuration
PROJECT_ROOT = Path(__file__).resolve().parent.parent

TEST_CSV = PROJECT_ROOT / "data/datasets/bayelemabaga/metadata/test.csv"
CHARSET_FILE = PROJECT_ROOT / "data/datasets/alphabet/charset.json"
MODEL_FILE = PROJECT_ROOT / "models/bambara_crnn/best_model.pdparams"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
RESULTS_FILE = OUTPUT_DIR / "test_predictions.csv"

BATCH_SIZE = 2
WIDTH_REDUCTION = 4


def load_charset():
    with CHARSET_FILE.open(encoding="utf-8") as f:
        data = json.load(f)

    char_to_id = data["char_to_id"]
    id_to_char = {value: key for key, value in char_to_id.items()}

    return id_to_char, data["blank_id"]


def ctc_decode(predictions, id_to_char, blank_id, input_length):
    result = []
    previous = blank_id

    for char_id in predictions[:input_length]:
        char_id = int(char_id)

        if char_id != blank_id and char_id != previous:
            result.append(id_to_char.get(char_id, ""))

        previous = char_id

    return "".join(result)


def edit_distance(reference, prediction):
    previous_row = list(range(len(prediction) + 1))

    for i, ref_char in enumerate(reference, start=1):
        current_row = [i]

        for j, pred_char in enumerate(prediction, start=1):
            cost = 0 if ref_char == pred_char else 1

            current_row.append(
                min(
                    current_row[-1] + 1,
                    previous_row[j] + 1,
                    previous_row[j - 1] + cost,
                )
            )

        previous_row = current_row

    return previous_row[-1]


def main():
    if not TEST_CSV.is_file():
        raise FileNotFoundError(f"CSV introuvable : {TEST_CSV}")

    if not MODEL_FILE.is_file():
        raise FileNotFoundError(f"Modèle introuvable : {MODEL_FILE}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Utiliser le GPU
    paddle.set_device("gpu")

    print("Chargement de l'alphabet...")
    id_to_char, blank_id = load_charset()

    print("Chargement du jeu de test...")
    loader = create_dataloader(
        csv_file=TEST_CSV,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    print("Chargement du meilleur modèle...")
    model = load_model()
    state_dict = paddle.load(str(MODEL_FILE))
    model.set_state_dict(state_dict)
    model.eval()

    total_edits = 0
    total_characters = 0
    perfect = 0
    incorrect = 0
    total_samples = 0

    records = loader.dataset.records

    with RESULTS_FILE.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image",
                "reference",
                "prediction",
                "errors",
                "cer",
            ],
        )
        writer.writeheader()

        record_index = 0

        print("\nÉvaluation en cours...\n")

        with paddle.no_grad():
            for batch_number, batch in enumerate(loader, start=1):
                images, labels, input_lengths, label_lengths, texts = batch

                logits = model(images)
                predictions = paddle.argmax(logits, axis=2).numpy()
                lengths = input_lengths.numpy()

                for i, reference in enumerate(texts):
                    prediction = ctc_decode(
                        predictions[:, i],
                        id_to_char,
                        blank_id,
                        int(lengths[i]),
                    )

                    errors = edit_distance(reference, prediction)
                    ref_length = len(reference)

                    total_edits += errors
                    total_characters += ref_length
                    total_samples += 1

                    if errors == 0:
                        perfect += 1
                    else:
                        incorrect += 1

                    sample_cer = (
                        errors / ref_length if ref_length > 0 else 0.0
                    )

                    writer.writerow({
                        "image": records[record_index]["image"],
                        "reference": reference,
                        "prediction": prediction,
                        "errors": errors,
                        "cer": sample_cer,
                    })

                    record_index += 1

                if batch_number % 100 == 0:
                    print(
                        f"Progression : {total_samples}/"
                        f"{len(records)} images"
                    )

    global_cer = (
        total_edits / total_characters
        if total_characters > 0
        else 0.0
    )

    accuracy = (
        perfect / total_samples * 100
        if total_samples > 0
        else 0.0
    )

    print("\n========== RÉSULTATS OCR ==========")
    print(f"Images évaluées       : {total_samples}")
    print(f"Textes parfaits       : {perfect}")
    print(f"Textes avec erreurs   : {incorrect}")
    print(f"Nombre d'erreurs      : {total_edits}")
    print(f"Nombre de caractères  : {total_characters}")
    print(f"CER global            : {global_cer:.6%}")
    print(f"Textes parfaits       : {accuracy:.2f}%")
    print("===================================")

    print(f"\nRésultats enregistrés dans : {RESULTS_FILE}")


if __name__ == "__main__":
    main()
