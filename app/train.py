
import csv
import json
import time
from pathlib import Path

import numpy as np
import paddle

from data_loader import create_dataloader
from model import load_model


# ==========================================
# 1. CONFIGURATION
# ==========================================

BATCH_SIZE = 2
EPOCHS = 10
LEARNING_RATE = 0.0001

CHECKPOINT_INTERVAL = 500
PROGRESS_INTERVAL = 100

TRAIN_FILE = "data/datasets/bayelemabaga/metadata/train.csv"
VAL_FILE = "data/datasets/bayelemabaga/metadata/val.csv"

MODEL_DIR = Path("models/bambara_crnn")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_DIR = MODEL_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HISTORY_FILE = OUTPUT_DIR / "training_history.csv"

paddle.set_device("gpu")


# ==========================================
# 2. CHARGEMENT DE L'ALPHABET
# ==========================================

with open(
    "data/datasets/alphabet/charset.json",
    encoding="utf-8"
) as f:
    charset = json.load(f)

id_to_char = {
    int(index): char
    for char, index in charset["char_to_id"].items()
}


# ==========================================
# 3. DISTANCE D'ÉDITION
# ==========================================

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


# ==========================================
# 4. DÉCODAGE CTC
# ==========================================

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


# ==========================================
# 5. PRÉPARATION DES DONNÉES
# ==========================================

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


# ==========================================
# 6. MODÈLE ET OPTIMISEUR
# ==========================================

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


# ==========================================
# 7. REPRISE AUTOMATIQUE
# ==========================================

start_epoch = 1
start_batch = 0
best_val_loss = float("inf")
saved_epoch_loss = 0.0

checkpoint_path = CHECKPOINT_DIR / "latest_checkpoint.pdckpt"

if checkpoint_path.exists():

    print("\nCheckpoint trouvé. Chargement...")

    checkpoint = paddle.load(str(checkpoint_path))

    model.set_state_dict(checkpoint["model_state"])
    optimizer.set_state_dict(checkpoint["optimizer_state"])

    start_epoch = checkpoint["epoch"]
    start_batch = checkpoint["batch"]
    best_val_loss = checkpoint["best_val_loss"]
    saved_epoch_loss = checkpoint.get("epoch_loss", 0.0)

    print("Reprise de l'entraînement :")
    print("Époque :", start_epoch)
    print("Batch :", start_batch)
    print("Meilleure validation :", best_val_loss)

else:

    print("\nAucun checkpoint trouvé. Nouvel entraînement.")


# ==========================================
# 8. SAUVEGARDE DES CHECKPOINTS
# ==========================================

def save_checkpoint(
    epoch,
    batch,
    optimizer,
    best_val_loss,
    epoch_loss
):

    checkpoint = {
        "epoch": epoch,
        "batch": batch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "best_val_loss": best_val_loss,
        "epoch_loss": epoch_loss,
    }

    checkpoint_path = CHECKPOINT_DIR / "latest_checkpoint.pdckpt"
    temporary_path = CHECKPOINT_DIR / "latest_checkpoint.tmp"

    paddle.save(checkpoint, str(temporary_path))
    temporary_path.replace(checkpoint_path)

    print(
        f"\nCheckpoint sauvegardé : "
        f"époque {epoch}, batch {batch}"
    )


# ==========================================
# 9. HISTORIQUE CSV
# ==========================================

def save_history(epoch, train_loss, val_loss, cer, duration):

    file_exists = HISTORY_FILE.exists()

    with open(
        HISTORY_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        if not file_exists:
            writer.writerow([
                "epoch",
                "train_loss",
                "validation_loss",
                "CER",
                "duration_seconds"
            ])

        writer.writerow([
            epoch,
            train_loss,
            val_loss,
            cer,
            duration
        ])


# ==========================================
# 10. ÉVALUATION
# ==========================================

def evaluate():

    model.eval()

    total_loss = 0.0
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

            loss_value = float(loss.numpy().mean())

            if not np.isfinite(loss_value):
                raise RuntimeError(
                    "Perte de validation non finie."
                )

            predictions = ctc_decode(logits, input_lengths)

            for reference, prediction in zip(texts, predictions):

                total_errors += edit_distance(
                    reference,
                    prediction
                )

                total_characters += len(reference)

            total_loss += loss_value
            total_batches += 1

    average_loss = total_loss / max(total_batches, 1)

    cer = total_errors / max(total_characters, 1)

    model.train()

    return average_loss, cer


# ==========================================
# 11. DÉBUT DE L'ENTRAÎNEMENT
# ==========================================

print("\nDébut de l'entraînement OCR Bambara")
print("GPU :", paddle.device.get_device())
print("Images d'entraînement :", len(train_loader.dataset))
print("Images de validation :", len(val_loader.dataset))
print("Batch size :", BATCH_SIZE)
print("Époques :", EPOCHS)

if start_epoch > EPOCHS:
    print("Toutes les époques sont déjà terminées.")

for epoch in range(start_epoch, EPOCHS + 1):

    model.train()

    # Restaurer la progression si on reprend un checkpoint
    if epoch == start_epoch:
        batches = start_batch
        epoch_loss = saved_epoch_loss
    else:
        batches = 0
        epoch_loss = 0.0

    start_time = time.time()

    for batch_index, batch in enumerate(train_loader, start=1):

        # Ignorer les batches déjà traités
        if epoch == start_epoch and batch_index <= start_batch:
            continue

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
        batches = batch_index

        # Sauvegarde périodique
        if batches % CHECKPOINT_INTERVAL == 0:

            save_checkpoint(
                epoch,
                batches,
                optimizer,
                best_val_loss,
                epoch_loss
            )

        # Affichage de la progression
        if batches % PROGRESS_INTERVAL == 0:

            average_loss = epoch_loss / batches
            elapsed = time.time() - start_time

            print(
                f"Époque {epoch}/{EPOCHS} | "
                f"Batch {batches}/{len(train_loader)} | "
                f"Loss moyenne : {average_loss:.4f} | "
                f"Temps : {elapsed / 60:.1f} min"
            )

    # ======================================
    # 12. VALIDATION
    # ======================================

    train_loss = epoch_loss / max(batches, 1)

    val_loss, cer = evaluate()

    elapsed = time.time() - start_time

    print(f"\nÉpoque {epoch}/{EPOCHS}")
    print(f"Train loss : {train_loss:.4f}")
    print(f"Validation loss : {val_loss:.4f}")
    print(f"CER : {cer:.4f} ({cer * 100:.2f} %)")
    print(f"Durée : {elapsed:.1f} secondes")

    # Historique CSV
    save_history(
        epoch,
        train_loss,
        val_loss,
        cer,
        elapsed
    )

    # ======================================
    # 13. MEILLEUR MODÈLE
    # ======================================

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        paddle.save(
            model.state_dict(),
            str(MODEL_DIR / "best_model.pdparams")
        )

        print("Meilleur modèle sauvegardé !")

    # ======================================
    # 14. DERNIER MODÈLE
    # ======================================

    paddle.save(
        model.state_dict(),
        str(MODEL_DIR / "last_model.pdparams")
    )

    # Sauvegarder l'état pour passer à l'époque suivante
    if epoch < EPOCHS:

        save_checkpoint(
            epoch + 1,
            0,
            optimizer,
            best_val_loss,
            0.0
        )

    else:

        checkpoint_path.unlink(missing_ok=True)

    print("Dernier modèle sauvegardé.")


# ==========================================
# 15. FIN
# ==========================================

print("\nEntraînement terminé.")
print("Meilleure perte de validation :", best_val_loss)
print("Modèles enregistrés dans :", MODEL_DIR)
print("Historique :", HISTORY_FILE)