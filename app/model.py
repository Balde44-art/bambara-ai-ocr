import json
from pathlib import Path

import paddle
import paddle.nn as nn


BASE = Path(__file__).resolve().parent.parent
CHARSET_FILE = BASE / "data/datasets/alphabet/charset.json"


class BambaraCRNN(nn.Layer):

    def __init__(self, num_classes):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2D(1, 32, 3, padding=1),
            nn.BatchNorm2D(32),
            nn.ReLU(),
            nn.MaxPool2D(2, 2),

            nn.Conv2D(32, 64, 3, padding=1),
            nn.BatchNorm2D(64),
            nn.ReLU(),
            nn.MaxPool2D(2, 2),

            nn.Conv2D(64, 128, 3, padding=1),
            nn.BatchNorm2D(128),
            nn.ReLU(),
            nn.MaxPool2D((2, 1), (2, 1)),

            nn.Conv2D(128, 128, 3, padding=1),
            nn.BatchNorm2D(128),
            nn.ReLU(),
            nn.MaxPool2D((2, 1), (2, 1)),
        )

        self.rnn = nn.GRU(
            input_size=128,
            hidden_size=128,
            direction="bidirectional",
            time_major=False
        )

        self.classifier = nn.Linear(256, num_classes)

    def forward(self, images):
        features = self.cnn(images)

        features = paddle.mean(features, axis=2)
        features = paddle.transpose(features, [0, 2, 1])

        sequence, _ = self.rnn(features)

        logits = self.classifier(sequence)

        return paddle.transpose(logits, [1, 0, 2])


def load_model():
    with CHARSET_FILE.open(encoding="utf-8") as f:
        charset = json.load(f)

    num_classes = charset["num_classes"]

    return BambaraCRNN(num_classes)
