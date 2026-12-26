# Deep Learning-Based Detection of Acute Lymphoblastic Leukemia Using CNN

An end-to-end, research-grade AI web application built with **TensorFlow/Keras**, **Flask**, **SQLite**, **Bootstrap 5**, and **Chart.js** to classify microscopic white blood cell images into **Normal Cells** and **Leukemia-Affected Cells (Acute Lymphoblastic Leukemia)**.

> **Disclaimer:** This project is an **educational and research prototype**, not a certified clinical diagnostic device. Prediction confidence scores represent raw CNN sigmoid output probabilities and must not be treated as confirmed medical diagnoses.

---

## Abstract

Acute Lymphoblastic Leukemia (ALL) is an aggressive hematologic malignancy marked by the abnormal proliferation of immature lymphoblasts in the blood and bone marrow. Manual microscopic inspection of peripheral blood smears is labor-intensive and prone to inter-observer variability. This project implements a Convolutional Neural Network (CNN) trained on genuine microscopic cell images from the **ISBI 2019 C-NMC Challenge** dataset with **strict patient-level separation** to prevent data leakage, deployed through a secure, modern healthcare AI web dashboard.

---

## Problem Statement

Traditional manual screening requires experienced hematologists to visually inspect hundreds of stained blood cell slides, which can be slow and subjective. There is a need for an accessible, transparent, and reproducible deep learning prototype that demonstrates automated cell classification, displays genuine evaluation metrics, and stores user analysis history securely.

---

## Objectives

1. Prepare a genuine, publicly available ALL microscopic blood cell dataset with zero patient-level data leakage.
2. Design and implement a modular CNN architecture with batch normalization, dropout, data augmentation, and sigmoid binary classification.
3. Train and evaluate the model strictly on unseen test patient images, generating accuracy/loss graphs, confusion matrix, precision, recall, and F1-score.
4. Deploy the trained model in a secure Flask web application with authentication, CSRF protection, image validation, and private history tracking.
5. Present interactive analytics and prediction history through a responsive medical AI dashboard.

---

## Existing System vs Proposed System

| Aspect | Existing Manual Workflow | Proposed CNN Web Prototype |
|---|---|---|
| Screening Process | Manual microscopy by specialists | Automated image preprocessing & CNN inference |
| Turnaround Time | Minutes to hours per slide set | Seconds per single-cell image on CPU |
| Reproducibility | Subject to observer fatigue/bias | Deterministic model inference & logged history |
| Transparency | Limited quantitative tracking | Real evaluation curves, confusion matrix & confidence scores |

---

## Technology Stack

- **Deep Learning:** TensorFlow 2.13.0, Keras 2.13.1
- **Image Processing & Data:** NumPy 1.24.3, OpenCV 4.9.0.80, Pillow 10.4.0, PyArrow 14.0.2
- **Evaluation & Visualization:** scikit-learn 1.3.2, Matplotlib 3.7.5, Chart.js 4.4
- **Backend & Database:** Python 3.8.5, Flask 3.0.3, Werkzeug 3.0.4, SQLite
- **Frontend:** HTML5, CSS3, Bootstrap 5.3, Bootstrap Icons, JavaScript

---

## Dataset Source & Citation

- **Dataset:** C-NMC 2019 (ISBI 2019 ALL Challenge)
- **Repository:** [dwb2023/cnmc-leukemia-2019 on Hugging Face](https://huggingface.co/datasets/dwb2023/cnmc-leukemia-2019)
- **License:** MIT (as listed on repository metadata)
- **Citation:** Mourya, S., Kant, S., Kumar, P., Gupta, A., & Gupta, R. (2019). *ALL Challenge dataset of ISBI 2019 (C-NMC 2019)* (Version 1). The Cancer Imaging Archive. DOI: `10.7937/tcia.2019.dc64i46r`

### Dataset Preparation & Leakage Prevention

Run `python -m model.prepare_dataset` to download representative Parquet shards from Hugging Face, verify image integrity, remove duplicates, and split images strictly by **`subject_id`** (70% train / 15% validation / 15% test per class). Exact counts and patient distribution are saved to `dataset_summary.json`.

---

## CNN Architecture

Implemented in `model/cnn_model.py`:

1. **Input Layer:** `128 × 128 × 3` RGB images normalized to `[0, 1]`
2. **Training-Only Data Augmentation:** RandomFlip, RandomRotation, RandomZoom, RandomContrast
3. **Conv Block 1:** `Conv2D(32, 3×3)` → `BatchNormalization` → `ReLU` → `MaxPooling2D(2×2)` → `Dropout(0.15)`
4. **Conv Block 2:** `Conv2D(64, 3×3)` → `BatchNormalization` → `ReLU` → `MaxPooling2D(2×2)` → `Dropout(0.20)`
5. **Conv Block 3:** `Conv2D(128, 3×3)` → `BatchNormalization` → `ReLU` → `MaxPooling2D(2×2)` → `Dropout(0.25)`
6. **Classification Head:** `GlobalAveragePooling2D` → `Dense(128)` → `BatchNormalization` → `ReLU` → `Dropout(0.40)` → `Dense(1, sigmoid)`

- **Loss:** Binary Cross-Entropy with balanced class weights
- **Optimizer:** Adam (`lr=0.001`)
- **Callbacks:** `ModelCheckpoint`, `EarlyStopping`, `ReduceLROnPlateau`

---

## Model Training & Evaluation Results

All results were generated genuinely by `python -m model.train` on CPU using **6 shards of C-NMC 2019** (**4,571 verified images** across **36 unique patients** with **zero patient-level overlap** between splits) and saved inside `model/results/`:

### Dataset Split Summary (`dataset_summary.json`)
| Split | Patients | Normal Cells | Leukemia-Affected Cells | Total |
|---|---|---|---|---|
| Train | 26 | 603 | 2,661 | 3,264 |
| Validation | 5 | 162 | 565 | 727 |
| Test (Unseen) | 5 | 119 | 461 | 580 |
| **Total** | **36** | **884** | **3,687** | **4,571** |

### Genuine Evaluation Metrics (Unseen Patient-Independent Test Set)
| Metric | Value |
|---|---|
| Training Accuracy (Epoch 10) | `81.71%` |
| Validation Accuracy (Epoch 10) | `81.16%` (`val_loss: 0.3492`) |
| **Unseen Test Accuracy** | **`83.28%`** |
| Precision (Leukemia) | `82.97%` (Weighted: `84.27%`) |
| Recall (Leukemia) | `99.35%` (Weighted: `83.28%`) |
| F1-Score (Leukemia) | `90.42%` (Weighted: `78.85%`) |
| Normal Class Precision / Recall / F1 | `89.29%` / `21.01%` / `34.01%` |
| Training Duration (10 epochs, CPU) | `654.0s` |

> **Transparency Note:** The model achieves very high recall on Leukemia-Affected cells (`99.35%`), while Normal cell recall is lower (`21.01%`) due to the patient-level class imbalance across the 6 extracted shards (`29` Leukemia vs `7` Normal patients). Training on all 13 shards with stronger balancing/fine-tuning is recommended for future improvement.

Generated artifacts in `model/results/`:
- `evaluation_metrics.json`
- `classification_report.txt`
- `accuracy_curve.png`
- `loss_curve.png`
- `confusion_matrix.png`

---

## Application Features & Security

- **Authentication:** Secure registration, login, logout with Werkzeug password hashing and HTTP-only SameSite cookies.
- **CSRF Protection:** Token validation on every POST form.
- **Upload Security:** Extension allow-list (`jpg`, `jpeg`, `png`), 10 MB size cap, Pillow image-content verification, UUID-renamed storage in private `data/uploads/`, and owner-authorized image serving via `/uploads/<id>`.
- **Dashboard & Analytics:** Statistic cards, recent predictions, and interactive Chart.js visualizations.
- **History Management:** Thumbnail table, class filter (`All`, `Normal`, `Leukemia`), individual delete, and clear-all controls.

---

## Installation & Execution

```powershell
# 1. Activate the virtual environment
.venv\Scripts\activate

# 2. (Optional) Re-download and prepare dataset
python -m model.prepare_dataset

# 3. Train and evaluate the CNN model
python -m model.train

# 4. Run end-to-end verification tests
python verify_all.py

# 5. Start the Flask web application
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

---

## Limitations

- Trained on a CPU environment using a representative subset of C-NMC 2019 shards (`128×128` input resolution).
- Designed strictly for academic demonstration and research; requires clinical validation and regulatory approval before any real-world diagnostic use.
- Binary classification distinguishes only `Normal` vs `Leukemia-Affected` cells (does not classify ALL subtypes such as Early Pre-B, Pre-B, Pro-B).

## Future Enhancements

- Train on all 13 shards with GPU acceleration and higher input resolution (`224×224`).
- Explore transfer learning (e.g., EfficientNet, MobileNetV2, ResNet50).
- Add Grad-CAM heatmap visualization for explainable AI (XAI).
- Extend to multi-class subtype classification and PDF report export.
