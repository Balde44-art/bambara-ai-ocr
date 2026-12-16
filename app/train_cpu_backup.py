import csv
import json
import time
from pathlib import Path

import numpy as np
import paddle

from data_loader import create_dataloader
from model import load_model



# Configuration
BATCH_SIZE = 2
EPOCHS = 10
LEARNING_RATE = 0.0001

TRAIN_FILE = "data/datasets/bayelemabaga/metadata/train.csv"
VAL_FILE = "data/datasets/bayelemabaga/metadata/val.csv"

MODEL_DIR = Path("models/bambara_crnn")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

paddle.set_device("gpu")

# Charger le nouvel alphabet
with open("data/datasets/alphabet/charset.json", encoding="utf-8") as f:
    charset = json.load(f)

id_to_char = {
    int(index): char
    for char, index in charset["char_to_id"].items()
}



# Calcul de la distance d'édition
def edit_distance(reference, prediction):
    previous = list(range(len(prediction) + 1))

    for i, ref_char in enumerate(reference, 1):
        current = [i]

        for j, pred_char in enumerate(prediction, 1):
            cost = 0 if ref_char == pred_char else 1

            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + cost
            ))

        previous = current

    return previous[-1]


# Décodage CTC glouton
def ctc_decode(logits, input_lengths):
    predictions = paddle.argmax(logits, axis=2).numpy()

    decoded = []

    for batch_index, length in enumerate(input_lengths.numpy()):
        sequence = predictions[:int(length), batch_index]

        result = []
        previous = -1

        for token in sequence:
            token = int(token)

            if token != 0 and token != previous:
                result.append(id_to_char[token])

            previous = token

        decoded.append("".join(result))

    return decoded


# Préparer les données
train_loader = create_dataloader(
    TRAIN_FILE,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = create_dataloader(
    VAL_FILE,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# Créer le modèle
model = load_model()

criterion = paddle.nn.CTCLoss(
    blank=0,
    reduction="mean"
)

optimizer = paddle.optimizer.Adam(
    learning_rate=LEARNING_RATE,
    parameters=model.parameters(),
    grad_clip=paddle.nn.ClipGradByGlobalNorm(5.0)
)


# Évaluation
def evaluate():
    model.eval()

    total_loss = 0
    total_batches = 0
    total_errors = 0
    total_characters = 0

    with paddle.no_grad():

        for batch in val_loader:
            images, labels, input_lengths, label_lengths, texts = batch

            logits = model(images)

            log_probs = paddle.nn.functional.log_softmax(
                logits,
                axis=2
            )

            loss = criterion(
                log_probs,
                labels,
                input_lengths,
                label_lengths
            )

            if not np.isfinite(float(loss.numpy().mean())):
                raise RuntimeError("Perte de validation non finie.")

            predictions = ctc_decode(logits, input_lengths)

            for reference, prediction in zip(texts, predictions):
                total_errors += edit_distance(reference, prediction)
                total_characters += len(reference)

            total_loss += float(loss.numpy().mean())
            total_batches += 1

    average_loss = total_loss / max(total_batches, 1)

    cer = total_errors / max(total_characters, 1)

    model.train()

    return average_loss, cer


# Entraînement
best_val_loss = float("inf")

print("\nDébut de l'entraînement OCR Bambara")
print("Nombre d'images d'entraînement :", len(train_loader.dataset))
print("Nombre d'images de validation :", len(val_loader.dataset))
print("Batch size :", BATCH_SIZE)
print("Époques :", EPOCHS)


for epoch in range(1, EPOCHS + 1):

    model.train()

    epoch_loss = 0
    batches = 0

    start_time = time.time()

    for batch in train_loader:

        images, labels, input_lengths, label_lengths, texts = batch

        optimizer.clear_grad()

        logits = model(images)

        log_probs = paddle.nn.functional.log_softmax(
            logits,
            axis=2
        )

        loss = criterion(
            log_probs,
            labels,
            input_lengths,
            label_lengths
        )

        loss_value = float(loss.numpy().mean())

        if not np.isfinite(loss_value):
            raise RuntimeError(
                f"Perte non finie pendant l'époque {epoch}."
            )

        loss.backward()
        optimizer.step()

        epoch_loss += loss_value
        batches += 1

    train_loss = epoch_loss / max(batches, 1)

    val_loss, cer = evaluate()

    elapsed = time.time() - start_time

    print(f"\nÉpoque {epoch}/{EPOCHS}")
    print(f"Train loss : {train_loss:.4f}")
    print(f"Validation loss : {val_loss:.4f}")
    print(f"CER : {cer:.4f} ({cer * 100:.2f} %)")
    print(f"Durée : {elapsed:.1f} secondes")

    # Sauvegarder le meilleur modèle
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        paddle.save(
            model.state_dict(),
            str(MODEL_DIR / "best_model.pdparams")
        )

        print("Meilleur modèle sauvegardé !")

    # Sauvegarder le dernier état
    paddle.save(
        model.state_dict(),
        str(MODEL_DIR / "last_model.pdparams")
    )


print("\nEntraînement terminé.")
print("Meilleure perte de validation :", best_val_loss)
print("Modèles enregistrés dans :", MODEL_DIR)
