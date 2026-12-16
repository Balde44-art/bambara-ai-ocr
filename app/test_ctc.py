import paddle

from data_loader import create_dataloader
from model import load_model


paddle.set_device("cpu")

loader = create_dataloader(
    "data/datasets/synthetic/train.csv",
    batch_size=8,
    shuffle=False
)

images, labels, input_lengths, label_lengths, texts = next(iter(loader))

model = load_model()
model.train()

logits = model(images)

log_probs = paddle.nn.functional.log_softmax(
    logits,
    axis=2
)

# Vérifier les longueurs minimales nécessaires à CTC
for i in range(labels.shape[0]):
    target = labels[i, :label_lengths[i]].numpy().tolist()

    repeated = sum(
        target[j] == target[j - 1]
        for j in range(1, len(target))
    )

    minimum_length = len(target) + repeated

    actual_length = int(input_lengths[i])

    if actual_length < minimum_length:
        raise ValueError(
            f"Séquence trop courte pour CTC : "
            f"{actual_length} < {minimum_length}"
        )

criterion = paddle.nn.CTCLoss(
    blank=0,
    reduction="mean"
)

loss = criterion(
    log_probs,
    labels,
    input_lengths,
    label_lengths
)

print("Dimensions des logits :", logits.shape)
print("Longueurs des séquences :", input_lengths.numpy())
print("Longueurs des textes :", label_lengths.numpy())
print("Loss CTC :", float(loss))
print("Test CTC réussi.")
