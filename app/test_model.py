import paddle

from data_loader import create_dataloader
from model import load_model


paddle.set_device("cpu")

loader = create_dataloader(
    "data/datasets/synthetic/train.csv",
    batch_size=8,
    shuffle=False
)

images, labels, label_lengths, texts = next(iter(loader))

model = load_model()
model.eval()

with paddle.no_grad():
    logits = model(images)

print("Images :", images.shape)
print("Sortie du modèle :", logits.shape)
print("Nombre de classes :", logits.shape[2])
print("Nombre de caractères :", logits.shape[2] - 1)
print("Longueurs des textes :", label_lengths.numpy())
print("Test du modèle terminé.")
