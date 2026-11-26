# ESIDA --- Efficient Social Media Deepfake Detection, Localization, and Explanation Framework

ESIDA is a multiclass social-media image analysis framework that
classifies images as **Real**, **Synthetic**, or **Tampered**. It uses
an ImageNet-pretrained EfficientNetV2L model for classification and
conditional Grad-CAM visualizations to show image regions that
influenced a Tampered prediction.

> **Project status:** The existing core implementation includes
> classification and Grad-CAM visualization. Describe Streamlit
> deployment and LLM-assisted reporting as completed features only after
> they have been implemented and tested.

## Key Features

-   Three-class image classification: Real, Synthetic, and Tampered.
-   EfficientNetV2L backbone with ImageNet-pretrained weights.
-   Classification head: Global Average Pooling → Dense (512, GELU) →
    Dropout (0.4) → Dense (3, Softmax).
-   Conditional Grad-CAM visualization for Tampered predictions.
-   Evaluation on the SID-Set test split.
-   Modular design that can be extended with a web interface and
    optional LLM-assisted reporting.

## Reported Results

The current project evaluation reports the following results on the
SID-Set test split:

  Metric             Reported result
  ---------------- -----------------
  Test accuracy           **97.65%**
  Macro F1-score          **97.65%**
  Test images             **60,000**
  Classes                      **3**

### Per-class metrics

  Class         Precision   Recall   F1-score   Support
  ----------- ----------- -------- ---------- ---------
  Real             94.91%   98.28%     96.57%    20,000
  Synthetic        99.89%   99.98%     99.93%    20,000
  Tampered         98.28%   94.70%     96.46%    20,000

These are the results reported by the project evaluation, not a
controlled same-environment comparison with other systems.

## System Architecture

``` text
Input Social Media Image
          |
          v
 Image Preprocessing
          |
          v
   EfficientNetV2L
          |
          v
 Classification Head
          |
          v
 Prediction + Confidence
          |
     +----+-------------------+
     |                        |
     v                        v
 Real / Synthetic          Tampered
     |                        |
     v                        v
 Classification          Grad-CAM
                          Visualization
     |                        |
     +-----------+------------+
                 |
                 v
          Display Results
```

An optional LLM reporting component can be connected after inference.
The LLM should describe the model output cautiously: a heatmap indicates
regions that influenced the prediction; it does not prove that those
regions were manipulated.

## Model Configuration

  Component          Configuration
  ------------------ ---------------------------------------------------
  Backbone           EfficientNetV2L
  Initial weights    ImageNet
  Input resolution   480 × 480 RGB
  Pooling            Global Average Pooling
  Dense layer        512 units, GELU
  Dropout            0.4
  Output layer       3 units, Softmax
  Precision          Mixed precision (`mixed_float16`) during training

### Training approach

The training code uses two phases:

1.  **Warm-up:** Freeze the EfficientNetV2L backbone and train the
    classification head.
2.  **Fine-tuning:** Unfreeze the backbone and continue training with a
    lower learning rate.

See `src/train.py` for the exact configuration.

## Dataset

The project uses the SID-Set / SIDA dataset as described in the project
report.

  Split                 Real     Synthetic      Tampered         Total
  ------------ ------------- ------------- ------------- -------------
  Train               70,000        70,000        70,000       210,000
  Validation          10,000        10,000        10,000        30,000
  Test                20,000        20,000        20,000        60,000
  **Total**      **100,000**   **100,000**   **100,000**   **300,000**

The dataset is not included in this repository. Obtain it from its
authorized source. Do not upload restricted dataset contents or
credentials to GitHub.

Example directory layout:

``` text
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

Follow the actual paths and class names expected by the scripts in your
checkout. If your dataset also uses mask folders, preserve the structure
expected by the relevant code.

## Repository Structure

The following is an indicative overview of the project files:

``` text
DeepFakeDetection/
├── data/                  # Dataset files (not committed)
├── weights/               # Trained model weights (not committed)
├── src/
│   ├── model_lib.py       # Model architecture
│   ├── train.py           # Training and fine-tuning
│   ├── test.py            # Testing / visualization utilities
│   ├── final_eval.py      # Final evaluation
│   ├── benchmark_eval.py  # Benchmarking script, if present
│   ├── debug.py           # Debugging utilities
│   └── ...
├── results/               # Evaluation outputs
└── README.md
```

Check the repository for the current file list and use the script names
available in your checkout.

## Requirements

The project uses Python and TensorFlow/Keras. Install the dependencies
required by the scripts in your environment. A starting point is:

``` bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows

pip install --upgrade pip
pip install tensorflow numpy pandas scikit-learn matplotlib opencv-python pillow
```

Use a TensorFlow build compatible with your hardware, CUDA/cuDNN setup,
and project environment. The command above is not a pinned, fully
reproducible environment specification.

## Running the Project

Run commands from the repository root. Adjust paths and script names if
your local checkout differs.

### Train

``` bash
python src/train.py
```

Ensure the dataset is arranged in the paths expected by `src/train.py`.

### Evaluate

``` bash
python src/final_eval.py
```

A trained checkpoint is required. Check the configured checkpoint path
before running.

### Test / Grad-CAM visualization

``` bash
python src/test.py
```

Check the script for its expected image input and checkpoint arguments.

### Computational benchmarking

If `src/benchmark_eval.py` is present and configured:

``` bash
python src/benchmark_eval.py
```

When reporting performance, state the hardware, software versions, batch
size, warm-up procedure, and whether preprocessing is included in the
timing.

## Explainability and Localization: Scope

Grad-CAM produces a class-activation heatmap showing image regions that
influenced a model prediction. In this project, it is used conditionally
for Tampered predictions.

-   Grad-CAM is a post-hoc visualization method and does not add
    trainable parameters to the classifier.
-   A heatmap is **not** a pixel-accurate segmentation mask.
-   Do not report IoU, Dice, or pixel-level localization performance
    unless mask evaluation has actually been implemented against
    corresponding ground-truth masks.
-   Use the precise method name implemented in the code. Do not call it
    **Guided Grad-CAM** unless the implementation includes the Guided
    Backpropagation component required by that method.

## Planned Software Integration

The framework can be extended with a Streamlit interface:

1.  Upload an image.
2.  Run EfficientNetV2L classification.
3.  Display the predicted class and confidence scores.
4.  Generate and display Grad-CAM for a Tampered prediction.
5.  Optionally request an LLM-generated natural-language report.

The LLM is a reporting layer, not the source of the classifier's
decision. It must not claim that a highlighted region proves
manipulation. Store API keys in environment variables or a secrets
manager; never commit them to GitHub.

## Computational Evaluation

For a meaningful resource and latency assessment, report:

-   Total model parameters.
-   FLOPs or MACs, with the calculation method stated.
-   Model checkpoint size.
-   Average and percentile inference latency.
-   Throughput at a stated batch size.
-   Peak accelerator memory.
-   Hardware and software configuration.

Measure model-only inference separately from the complete pipeline.
End-to-end timing should state whether image decoding, resizing,
Grad-CAM generation, and LLM API time are included.

## Limitations

-   Classification performance depends on the dataset, split,
    preprocessing, and evaluation setup.
-   Comparisons with published SIDA results are comparisons against
    reported values, not necessarily controlled experiments under
    identical conditions.
-   Grad-CAM provides qualitative visual evidence and is not conclusive
    forensic proof.
-   LLM-generated text can be inaccurate and should be presented as
    automatically generated reporting, not verified forensic evidence.

## Future Work

-   Complete and evaluate the Streamlit deployment.
-   Integrate an optional LLM reporting module with appropriate
    safeguards.
-   Measure and publish computational-cost and end-to-end latency
    results.
-   Evaluate saliency-based localization against ground-truth masks, if
    suitable paired masks are available.

## Author

**Pyla Lova Chitti Babu**\
M.Tech, Information Technology\
Indian Institute of Information Technology Allahabad\
Roll Number: MSE2025005

## Citation and Acknowledgment

If you use SID-Set / SIDA, cite the dataset and associated research
publication according to the dataset provider's citation instructions.

------------------------------------------------------------------------

**Disclaimer:** ESIDA is an academic research project. Its predictions
and visualizations are model outputs and should not be treated as
conclusive forensic determinations.
