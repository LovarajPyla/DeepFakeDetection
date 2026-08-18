# Lightweight Social Media Image Deepfake Detection

A deepfake detection system based on **EfficientNetV2L** and **Guided GradCAM** for three-class classification of social media images as **Real, Synthetic, or Tampered**.

## Overview

This project implements a modular TensorFlow/Keras pipeline for training, evaluating, and interpreting an EfficientNetV2L-based image classification model on the SID-Set benchmark.

### Key features
- Three-class image classification: Real / Synthetic / Tampered
- EfficientNetV2L ImageNet-pretrained backbone
- Transfer learning followed by fine-tuning
- Mixed-precision training
- GPU acceleration with CUDA/TensorFlow
- Classification-report based evaluation
- Guided GradCAM visualization for interpretable predictions
- Separate training, evaluation, debugging, and inference scripts

## Dataset

The project was evaluated on the SID-Set benchmark containing **300,000 images**, balanced across three classes: 100,000 Real, 100,000 Synthetic, and 100,000 Tampered.

Split: **210,000 training / 30,000 validation / 60,000 test images**.

The dataset is **not included in this repository**. Expected local structure:

```text
data/
├── train/
│   ├── real/
│   ├── synthetic/
│   └── tampered/
├── val/
│   ├── real/
│   ├── synthetic/
│   └── tampered/
└── test/
    ├── real/
    ├── synthetic/
    └── tampered/
```

## Model Architecture

```text
Input Image (480 x 480 x 3)
            |
            v
EfficientNetV2L Backbone
(ImageNet pretrained)
            |
            v
Global Average Pooling
            |
            v
Dense(512, GELU)
            |
            v
Dropout(0.4)
            |
            v
3-Class Softmax
  Real / Synthetic / Tampered
                    |
                    v
              Guided GradCAM
              Localization
```

The model uses EfficientNetV2L for feature extraction and a custom classification head. Guided GradCAM is generated for tampered predictions to provide visual interpretability.

## Training

Training uses two phases:

1. **Warm-up:** EfficientNetV2L backbone frozen for 5 epochs.
2. **Fine-tuning:** Backbone unfrozen and fine-tuned with a lower learning rate.

Mixed precision is enabled through TensorFlow's `mixed_float16` policy.

From the project root:

```bash
python src/train.py
```

The training script expects the dataset under `./data` and saves checkpoints/model files under `./weights`.

## Evaluation

Evaluate the final model on the test split:

```bash
python src/final_eval.py
```

The script generates a classification report containing precision, recall, and F1-score for each class.

## Single Image Testing and Guided GradCAM

Run inference on an individual image:

```bash
python src/test.py
```

The script asks for a GPU ID and an image path, performs classification, and generates Guided GradCAM visualization.

Use `0` or `1` for a selected GPU, or `-1` for CPU execution.

## Debugging

```bash
python src/debug.py
```

This checks model loading, image ranges, and sample predictions.

## Project Structure

```text
DeepFakeDetection/
├── src/
│   ├── train.py
│   ├── final_eval.py
│   ├── test.py
│   ├── debug.py
│   └── model_lib.py
├── data/                  # Not included in Git
├── weights/               # Model weights, not included in Git
├── results/               # Generated evaluation results
├── MSE2025005_Report.pdf
├── MSE2025005_Project_PPT.pdf
└── README.md
```

## Results

According to the project report:

- **Best validation accuracy:** 98.66%
- **Test accuracy:** 97.65%
- **Test F1-score:** 97.65%

The model was trained using transfer learning and mixed-precision training on an NVIDIA RTX 4090 GPU.

## Technologies

Python, TensorFlow/Keras, EfficientNetV2L, OpenCV, NumPy, scikit-learn, Matplotlib, CUDA, NVIDIA GPU Computing, Guided GradCAM.

## Reproducibility Notes

The repository intentionally excludes the large dataset, Python virtual environment, and trained model weights. Create a fresh virtual environment and install the required dependencies instead of committing `df_env/`.

## Author

**Pyla Lova Chitti Babu**  
M.Tech Information Technology, IIIT Allahabad
