# Bambara AI OCR

**An experimental deep learning project for handwritten and printed Bambara text recognition.**

Bambara AI OCR is an open-source research project focused on Optical Character Recognition (OCR) for the Bambara language, one of the major national languages of Mali.

The project explores a deep learning approach based on a Convolutional Recurrent Neural Network (CRNN) combined with Connectionist Temporal Classification (CTC) to recognize Bambara text from images.

The long-term objective is to contribute to accessible OCR technology for under-resourced African languages.

---

## Project Objectives

- Develop an OCR system specifically designed for Bambara.
- Recognize Bambara characters, including language-specific diacritics.
- Build a reproducible synthetic image dataset from Bambara text.
- Train and evaluate a CRNN-based recognition model.
- Provide a foundation for future recognition of scanned historical and contemporary documents.

## Model Architecture

The current implementation uses a CRNN architecture.

The model consists of three main components:

1. **Convolutional Neural Network (CNN)**  
   Extracts visual features from input text images.

2. **Bidirectional Gated Recurrent Unit (BiGRU)**  
   Models sequential dependencies between character features.

3. **Connectionist Temporal Classification (CTC)**  
   Allows the model to learn text recognition without requiring character-level alignment.

### Current Configuration

| Parameter | Value |
|---|---:|
| Image height | 48 pixels |
| CNN channels | 32, 64, 128, 128 |
| Recurrent layer | Bidirectional GRU |
| GRU hidden size | 128 |
| Character vocabulary | 125 characters |
| CTC blank ID | 0 |
| Total output classes | 126 |
| Batch size | 2 |
| Training epochs | 10 |
| Learning rate | 0.0001 |
| Framework | PaddlePaddle |

The vocabulary includes Bambara-specific characters and diacritics.

## Dataset

The current training pipeline uses the **Bayelemabaga** Bambara text corpus.

Text is converted into grayscale synthetic images using multiple fonts.

### Dataset Partitions

| Partition | Number of images |
|---|---:|
| Training | 34,056 |
| Validation | 4,074 |
| Testing | 4,590 |
| **Total** | **42,720** |

The image generation pipeline uses four font families:

- Noto Sans
- DejaVu Sans
- Liberation Sans
- Noto Serif

### Image Generation Configuration

| Parameter | Value |
|---|---:|
| Image height | 48 pixels |
| Maximum text length | 150 characters |
| Supersampling factor | 2 |
| Random seed | 42 |
| Image format | PNG |
| Color mode | Grayscale |

The generated images and their corresponding metadata are stored locally and are not included in this Git repository.

### Dataset Source

The source corpus is maintained separately:

`../robotsmali-datasets/bayelemabaga`

Expected files:

```text
bayelemabaga/
├── train/
│   └── train.bam
├── valid/
│   └── dev.bam
└── test/
    └── test.bam
```

The corpus is distributed under **CC-BY-SA-4.0**. Users must consult its original license and attribution requirements before redistributing the source data or derivative datasets.

## Project Structure

```text
bambara-ai-ocr/
│
├── app/
│   ├── model.py
│   ├── train.py
│   ├── train_cpu_backup.py
│   ├── predict.ipynb
│   ├── evaluate.ipynb
│   ├── data_loader.py
│   ├── generate_bayelemabaga.py
│   ├── generate_dataset.py
│   ├── generate_samples.py
│   ├── charset.py
│   ├── audit_dataset.py
│   └── ...
│
├── data/
│   └── datasets/
│       ├── alphabet/
│       │   ├── bambara_alphabet.txt
│       │   └── charset.json
│       └── bayelemabaga/
│           └── .gitkeep
│
├── models/
│   └── bambara_crnn/
│
├── outputs/
│   └── training_history.csv
│
├── requirements-gpu.txt
├── LICENSE
└── README.md
```

Trained model weights, generated images, and dataset files are excluded from the Git repository.

## Installation

### Requirements

- Ubuntu or another Linux distribution
- Python 3.12
- NVIDIA GPU
- Compatible NVIDIA driver and CUDA runtime
- Git

The current training implementation is configured to use a GPU through PaddlePaddle.

### 1. Clone the repository

```bash
git clone https://github.com/Balde44-art/bambara-ai-ocr.git
cd bambara-ai-ocr
```

### 2. Create a virtual environment

Using `uv`:

```bash
uv venv --python 3.12 venv-gpu
source venv-gpu/bin/activate
```

### 3. Install dependencies

```bash
uv pip install -r requirements-gpu.txt
```

**Note:** The GPU dependency configuration is specific to the tested environment. PaddlePaddle, CUDA, and NVIDIA driver versions must be compatible with the target machine.

### 4. Install fonts

```bash
sudo apt update
sudo apt install fonts-noto-core fonts-dejavu-core fonts-liberation -y
```

The dataset generation script expects the following font files:

```text
/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf
/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf
/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf
```

## Dataset Preparation

Place the Bayelemabaga corpus in the expected sibling directory:

```text
Documents/
├── robotsmali-datasets/
│   └── bayelemabaga/
└── bamb-ocr/
    └── bambara-ai-ocr/
```

The corpus must contain the three partition files described above.

Generate the synthetic dataset from the project root:

```bash
python app/generate_bayelemabaga.py
```

This generates:

```text
data/datasets/bayelemabaga/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── metadata/
    ├── train.csv
    ├── val.csv
    ├── test.csv
    └── excluded.csv
```

## Training

Start training from the project root:

```bash
python app/train.py
```

The training script uses:

- Training metadata: `train.csv`
- Validation metadata: `val.csv`
- CTC loss
- Adam optimizer
- GPU acceleration

Model checkpoints and final weights are saved locally under:

```text
models/bambara_crnn/
```

The training history is recorded in:

```text
outputs/training_history.csv
```

## Prediction

The prediction script requires trained model weights.

After training, open `app/predict.ipynb` in Jupyter, set `IMAGE_PATH` to the image you want to recognize, and run the cells in order. The notebook loads the trained CRNN model, processes the image, and displays the recognized Bambara text.

## Evaluation

Open `app/evaluate.ipynb` in Jupyter and run the cells in order to evaluate the model on the test partition. The notebook calculates Character Error Rate (CER), based on character-level edit distance, and saves per-image predictions under `outputs/test_predictions.csv`.

### Experimental Results

The current model was evaluated on 4,590 synthetic test images.

| Metric | Result |
|---|---:|
| Test images | 4,590 |
| Exact text matches | 4,487 |
| Samples containing errors | 103 |
| Character errors | 117 |
| Reference characters | 179,419 |
| Character Error Rate (CER) | 0.0652% |
| Exact recognition rate | 97.76% |

These results are from a synthetic test set generated using the same general data-generation pipeline as the training set.

**Important:** These metrics do not establish equivalent performance on real scanned documents, photographs, manuscripts, or historical archives. Evaluation on real-world documents remains necessary.

## Current Limitations

The project is experimental and still under development.

Current limitations include:

- Evaluation is primarily based on synthetic text images.
- Real-world document recognition has not yet been established.
- Handwriting recognition requires further investigation.
- More diverse fonts, layouts, and document conditions are needed.
- The model requires further testing on unseen sources.

## Future Work

Planned development directions include:

- Evaluation on real Bambara documents.
- Expansion of the training corpus.
- Improved recognition of diacritics and rare characters.
- Support for historical documents and archival materials.
- Robustness against image noise, rotation, and degradation.
- Model optimization and deployment.
- Development of an accessible OCR interface.

## License

The source code is distributed under the **Apache License 2.0**. See the [LICENSE](LICENSE) file.

The Bayelemabaga source corpus has its own license, **CC-BY-SA-4.0**. The source corpus, generated datasets, and trained model weights must be considered separately when determining redistribution rights.

## Author

**Balde44-art**

GitHub: [https://github.com/Balde44-art](https://github.com/Balde44-art)

---

*Bambara AI OCR is an independent experimental project. Its goal is to contribute to the development of language technologies for Bambara and other under-resourced African languages.*