from data_loader import create_dataloader

loader = create_dataloader(
    "data/datasets/synthetic/train.csv",
    batch_size=8,
    shuffle=True
)

images, labels, label_lengths, texts = next(iter(loader))

print("Dimensions des images :", images.shape)
print("Dimensions des labels :", labels.shape)
print("Longueurs des labels :", label_lengths.numpy())
print("Nombre de textes :", len(texts))
print("Exemples de textes :", texts[:5])
print("Type des images :", images.dtype)
print("Valeur minimale :", float(images.min()))
print("Valeur maximale :", float(images.max()))
