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
│   ├── predict.py
│   ├── evaluate.py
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
│       │   └── charset