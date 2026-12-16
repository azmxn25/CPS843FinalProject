# CPS843 Final Project — Robust Handwritten Digit Recognition

**Course:** CPS 843 – Computer Vision  
**University:** Toronto Metropolitan University  
**Group:** 148  
**Authors:** Azman Nazim and Paul Kabbya  
**Term:** Fall 2026

## Project overview

Handwritten digit recognition is an important computer vision task used in optical character recognition (OCR), document digitization and automated data entry. Recognition becomes more challenging when images contain noise, are rotated or have limited resolution.

This project investigates how different image representations and training approaches affect classification accuracy under these conditions. Four classifiers are compared on the same handwritten digit dataset: a raw-pixel Support Vector Machine (SVM), a Histogram of Oriented Gradients (HOG) SVM, a Convolutional Neural Network (CNN), and a CNN trained with data augmentation.

The main objective is to determine which model performs best on clean images, how each model responds to Gaussian noise and rotation, and whether training-time augmentation improves robustness. The experiment is designed as a controlled comparison rather than an attempt to achieve state-of-the-art performance.

## Quick start

The experiment runs on a CPU; a GPU and external dataset download are not required. Python 3.11 or 3.12 is recommended.

Clone the repository and open the project folder in VS Code or a terminal:

```bash
git clone https://github.com/azmxn25/CPS843FinalProject.git
cd CPS843FinalProject
python -m venv .venv
```

Activate the virtual environment:

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS/Linux**

```bash
source .venv/bin/activate
```

Install the dependencies and run the experiment:

```bash
python -m pip install -r requirements.txt
python experiment.py
```

If a CPU-only PyTorch installation is needed, consult the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/). The script automatically creates the `outputs/` folder, trains all four classifiers, evaluates them and saves the results. Rerunning the experiment overwrites the generated files in that folder.

## Dataset and preprocessing

The experiment uses scikit-learn's bundled [Optical Recognition of Handwritten Digits dataset (`load_digits`)](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html).

| Dataset property | Value |
|---|---|
| Total images | 1,797 |
| Image dimensions | 8 × 8 pixels, grayscale |
| Classes | 10 (digits 0–9) |
| Original intensity range | 0–16 |
| Normalized intensity range | 0–1 |
| Split strategy | Stratified, random seed 42 |

| Partition | Images | Approximate proportion |
|---|---:|---:|
| Training | 1,078 | 60% |
| Validation | 359 | 20% |
| Testing | 360 | 20% |

All four models use the same data split. Images are normalized by dividing pixel values by 16. The HOG pipeline additionally resizes each image to 16 × 16 using bilinear interpolation. The validation set is used for model selection; the test set is reserved for final evaluation.

## Models and technical approach

| Model | Description |
|---|---|
| Pixel SVM | Flattens each normalized 8 × 8 image into 64 raw-pixel features and classifies it using an RBF-kernel SVM. |
| HOG SVM | Extracts 324 gradient features from each resized image using nine orientation bins, 4 × 4 pixel cells, 2 × 2 cell blocks and L2-Hys normalization; classifies using an RBF-kernel SVM. |
| CNN | Learns image features using two convolutional layers, ReLU activations, max pooling and two fully connected layers. |
| Augmented CNN | Uses the same architecture and training settings as the standard CNN, but applies random rotation and Gaussian noise to training images. |

### Experimental settings

- **SVM:** validation-based grid search over `C = [0.1, 1, 10, 100]` and `gamma = ["scale", 0.01, 0.1, 1]`. Both selected models use `C = 1` and `gamma = "scale"`.
- **CNN:** two 3 × 3 convolutional layers (16 and 32 filters), 2 × 2 max pooling after each convolution, then dense layers with 64 and 10 outputs. Each CNN has 13,706 trainable parameters.
- **Training:** Adam optimizer, learning rate 0.001, cross-entropy loss, 40 epochs and 17 minibatches per epoch (approximately 63–64 images per batch).
- **Augmentation:** each training image has a 75% probability of receiving a random rotation between −20° and +20°, followed by zero-mean Gaussian noise with a randomly sampled standard deviation between 0 and 0.25. Pixel values are clipped to [0, 1]. The remaining images are unchanged.
- **Checkpoint selection:** the earliest epoch with the highest clean validation accuracy is restored for each CNN.

### Evaluation procedure

After model selection, the four fixed classifiers are tested on the same 360 held-out images under seven conditions:

- Clean (no corruption).
- Gaussian noise with standard deviations of 0.10, 0.20 and 0.30.
- Positive rotations of 10°, 20° and 30°.

Noise and rotation are evaluated separately. A fixed noise seed (123) ensures that each classifier sees the same noise realizations at each severity. Rotations use bilinear interpolation, zero padding and unchanged image dimensions.

Performance is assessed using classification accuracy, macro-F1 (the unweighted mean of the ten class F1 scores), correct prediction counts, confusion matrices and qualitative image examples. Training loss and validation accuracy are also recorded for both CNNs.

## Experimental results

The following results are from the latest local execution of `experiment.py`. All 28 model/condition records were cross-checked between `outputs/results.json` and `outputs/metrics.csv`. Values below are percentages rounded to two decimal places.

### Validation performance

| Model | Validation accuracy (%) | Selected checkpoint |
|---|---:|---|
| Pixel SVM | 98.61 | `C = 1`, `gamma = scale` |
| HOG SVM | 98.33 | `C = 1`, `gamma = scale` |
| CNN | 97.21 | Epoch 33 |
| Augmented CNN | 95.82 | Epoch 39 |

### Clean test performance

| Model | Correct / 360 | Accuracy (%) | Macro-F1 (%) |
|---|---:|---:|---:|
| Pixel SVM | 355 / 360 | 98.61 | 98.61 |
| HOG SVM | 355 / 360 | 98.61 | 98.60 |
| CNN | 346 / 360 | 96.11 | 96.09 |
| Augmented CNN | 344 / 360 | 95.56 | 95.51 |

### Robustness test accuracy

The best accuracy in each condition is shown in bold (including ties).

| Test condition | Pixel SVM (%) | HOG SVM (%) | CNN (%) | Augmented CNN (%) |
|---|---:|---:|---:|---:|
| Clean | **98.61** | **98.61** | 96.11 | 95.56 |
| Noise (σ = 0.10) | 97.50 | **97.78** | 95.56 | 94.44 |
| Noise (σ = 0.20) | **96.67** | 88.33 | 89.72 | 87.22 |
| Noise (σ = 0.30) | **92.22** | 66.94 | 82.50 | 75.83 |
| Rotation 10° | 89.44 | **93.33** | 75.28 | 91.67 |
| Rotation 20° | 70.83 | 75.83 | 68.33 | **84.17** |
| Rotation 30° | 43.61 | 46.94 | 49.17 | **71.11** |

### Key findings

- Both SVMs achieved the highest clean test accuracy of **98.61%** (355 of 360 images).
- The Pixel SVM performed best under strong Gaussian noise (σ = 0.30), retaining **92.22%** accuracy. The HOG SVM dropped to 66.94%, suggesting sensitivity to noise-induced gradients.
- The HOG SVM performed best at 10° rotation (93.33%). The augmented CNN performed best at 20° and 30° rotation.
- At 30° rotation, augmentation improved CNN accuracy from 49.17% to **71.11%**, a gain of **21.94 percentage points** (79 additional correct predictions). Macro-F1 improved from 45.86% to 71.65%.
- Augmentation reduced clean-image accuracy by 0.56 percentage points and did not improve noise-only performance in this run. It therefore improved rotation tolerance rather than robustness to every corruption type.

Overall, the most suitable classifier depends on the expected degradation. The Pixel SVM is a strong baseline for clean and noisy low-resolution images, while the augmented CNN is preferable when larger rotations are present in this experiment.

## Repository structure and generated outputs

The core source files and automatically generated outputs are organized as follows:

```text
CPS843FinalProject/
├── README.md
├── requirements.txt
├── experiment.py
└── outputs/
    ├── results.json
    ├── metrics.csv
    ├── splits.npz
    ├── predictions.npz
    ├── CNN.pt
    ├── Augmented_CNN.pt
    ├── robustness.pdf
    ├── learning.pdf
    ├── confusion.pdf
    └── examples.pdf
```

| File | Description |
|---|---|
| [`experiment.py`](experiment.py) | Main experiment: preprocessing, training, evaluation and visualization. |
| [`requirements.txt`](requirements.txt) | Python dependencies. |
| [`outputs/results.json`](outputs/results.json) | Dataset splits, software versions, SVM search results, CNN learning histories and evaluation metrics. |
| [`outputs/metrics.csv`](outputs/metrics.csv) | All 28 model/condition results; accuracy and macro-F1 are stored as fractions from 0 to 1. |
| `outputs/splits.npz` | Saved training, validation and test indices. |
| `outputs/predictions.npz` | Ground-truth test labels and model predictions for each condition. |
| `outputs/CNN.pt`, `outputs/Augmented_CNN.pt` | Trained CNN model state dictionaries. |
| [`outputs/robustness.pdf`](outputs/robustness.pdf) | Test accuracy versus noise severity and rotation angle. |
| [`outputs/learning.pdf`](outputs/learning.pdf) | CNN training loss and clean validation accuracy over 40 epochs. |
| [`outputs/confusion.pdf`](outputs/confusion.pdf) | Confusion matrices for both CNNs at 30° rotation. |
| [`outputs/examples.pdf`](outputs/examples.pdf) | Representative clean, noisy and rotated digits with both CNN predictions. |

The figures are saved as PDFs for use in the technical report. The `outputs/` folder and its contents are generated by the script if they are not already present.

## Reproducibility and software

The latest local run recorded the following library versions:

| Library | Version |
|---|---|
| NumPy | 2.3.5 |
| SciPy | 1.17.0 |
| scikit-learn | 1.8.0 |
| scikit-image | 0.26.0 |
| PyTorch | 2.10.0+cpu |
| Matplotlib | 3.10.8 |

The script uses fixed random seeds for data splitting, CNN initialization, augmentation and batch ordering, enables deterministic PyTorch operations and uses two CPU threads. Small differences in CNN results may still occur across operating systems, hardware and library versions. The saved metrics and figures represent the reported local run; use the newly generated outputs when reproducing the experiment on a different system.

## Limitations and future work

The dataset contains small 8 × 8 images and the evaluation uses only one stratified split, one initialization and one test noise seed. Positive rotations are tested without an independent negative-rotation evaluation. The augmented CNN combines rotation and noise, so the effect of either transformation cannot be isolated. Results are descriptive of this experiment and do not establish statistical significance or performance on real scanned documents.

Future work could investigate separate noise-only and rotation-only augmentation, image deskewing, Gaussian smoothing before HOG extraction, multiple random seeds and larger datasets such as MNIST.

## References and resources

- C. Cortes and V. Vapnik, “Support-vector networks,” *Machine Learning*, 1995. [DOI](https://doi.org/10.1007/BF00994018)
- N. Dalal and B. Triggs, “Histograms of oriented gradients for human detection,” *IEEE CVPR*, 2005. [DOI](https://doi.org/10.1109/CVPR.2005.177)
- Y. LeCun et al., “Gradient-based learning applied to document recognition,” *Proceedings of the IEEE*, 1998. [DOI](https://doi.org/10.1109/5.726791)
- D. Hendrycks and T. Dietterich, “Benchmarking neural network robustness to common corruptions and perturbations,” *ICLR*, 2019. [Paper](https://arxiv.org/abs/1903.12261)
- E. Alpaydin and C. Kaynak, *Optical Recognition of Handwritten Digits*, UCI Machine Learning Repository, 1998. [Dataset](https://doi.org/10.24432/C50P49)
- [scikit-learn digits dataset documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)
- [scikit-image HOG documentation](https://scikit-image.org/docs/0.26.x/auto_examples/features_detection/plot_hog.html)
- [PyTorch documentation](https://docs.pytorch.org/)

The project uses public library APIs and does not require pretrained external model weights. Additional theoretical details, equations and experimental discussion are provided in the accompanying CPS843 final technical report.
