# AMCF: Audio-enhanced Multimodal Framework with Conditional Fusion for Aspect-Based Sentiment Analysis

This repository contains the official implementation of **AMCF**, an audio-enhanced multimodal framework for Aspect-Based Sentiment Analysis (ABSA).

## Overview

AMCF integrates acoustic information into multimodal ABSA for the first time, featuring:
- **Acoustic Token Adaptation (ATA)**: Compresses acoustic features into a single query-compatible token
- **Conditional Acoustic Fusion (CAF)**: Selectively integrates acoustic information for sentiment classification while preserving text-image structure for aspect extraction

## Requirements

```
torch>=1.12.0
transformers>=4.25.0
numpy>=1.21.0
tqdm>=4.62.0
scikit-learn>=1.0.0
librosa>=0.9.0
soundfile>=0.11.0
Pillow>=9.0.0
```

Install dependencies:
```bash
pip install -r requirements.txt
```

## Project Structure

```
AMCF/

├── model_trimodal.py              # AMCF—modal 
├── Audio_encoder/
│   ├── audio_adapter.py           # ATA module
│   ├── hubert_encoder.py          # HuBERT audio encoder
│   └── __init__.py
├── Text_encoder/
│   ├── sparse_attn_model.py       # Text encoder with EPE
│   ├── adaptive_span.py
│   ├── epe.py
│   └── fsa.py
├── PDQ/
│   ├── PDQ.py                     # PDQ module
│   ├── Qformer.py                 # Q-Former
│   ├── base_model.py
│   └── __init__.py
<<<<<<< HEAD
├── DQPSA_tri_dataset.py           # Multimodal dataset  (for MASC)
=======
├── DQPSA_tri_dataset.py           # Tri-modal dataset (for MASC)
>>>>>>> 3343a2dd8cf9990f591271f2d5ba9d545b44ef9b
├── DQPSA_dataset.py               # Bi-modal dataset (for MATE)
├── MASC_finetune_trimodal.py      # MASC training script
├── MATE_finetune.py               # MATE training script
├── eval_JMASA_dqpsa_style_trimodal.py  # JMASA evaluation
├── eval_MASC_trimodal.py          # MASC evaluation
└── extract_audio_features.py  # Audio feature extraction
```

## Usage

### 1. Audio Feature Extraction

Extract audio features using HuBERT:
```bash
python extract_audio_features_librosa.py \
    --audio_dir /path/to/audio \
    --output_dir /path/to/output \
    --model_name facebook/hubert-base \
    --splits train dev test
```

### 2. Training

**MATE (Aspect Extraction):**
```bash
python MATE_finetune.py \
    --train_data /path/to/train.pkl \
    --output_dir /path/to/output \
    --epochs 20 \
    --batch_size 8
```

**MASC (Sentiment Classification):**
```bash
python MASC_finetune_trimodal.py \
    --train_data /path/to/train.pkl \
    --audio_features /path/to/audio_features.pkl \
    --output_dir /path/to/output \
    --epochs 20 \
    --batch_size 8
```

### 3. Evaluation

**MASC:**
```bash
python eval_MASC_trimodal.py \
    --MASC_model /path/to/model \
    --test_ds /path/to/test.pkl \
    --audio_features /path/to/audio_features.pkl \
    --use_audio
```

**JMASA (Cascaded):**
```bash
python eval_JMASA_dqpsa_style_trimodal.py \
    --mate_model /path/to/mate_model \
    --masc_model /path/to/masc_model \
    --test_data /path/to/test.pkl \
    --audio_features /path/to/audio_features.pkl
```
