import paddle

from data_loader import create_dataloader
from model import load_model

paddle.set_device("cpu")

loader = create_dataloader(
    "data/datasets/synthetic/train.csv",
    batch_size=8,
    shuffle=True
)

images, labels, input_lengths, label_lengths, texts = next(iter(loader))

model = load_model()
model.train()

optimizer = paddle.optimizer.Adam(
    learning_rate=0.0001,
    parameters=model.parameters()
)

criterion = paddle.nn.CTCLoss(
    blank=0,
    reduction="mean"
)

# Première passe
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

print("Loss avant rétropropagation :", float(loss))

# Calcul des gradients
loss.backward()

# Vérification des gradients
gradient_found = any(
    parameter.grad is not None
    for parameter in model.parameters()
)

print("Gradients calculés :", gradient_found)

# Mise à jour des paramètres
optimizer.step()
optimizer.clear_grad()

print("Mise à jour des paramètres : réussie")
print("Test d'entraînement réussi.")
