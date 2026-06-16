# Seismocardiography (SCG) — Thesis Project

A deep learning framework for **seismocardiography (SCG)** signal classification. This project covers the full pipeline — from hardware data acquisition through preprocessing, deep learning model training (with TimeGAN-based augmentation), to real-time inference with a GUI.

---

## Project Structure

```
├── data_aquisition/          # PyQt5 GUI for real-time SCG data capture (USB hardware)
├── DL_Training/              # Model training — HVDNet classifier + TimeGAN augmentation
├── DL_Inference/             # PyQt5 GUI for loading trained models & running inference
├── auxillary_programs/       # Helper utilities (ECG/PPG analysis, TimeGAN viewer)
├── requirements.txt          # Python dependencies
└── .gitignore
```

> **Note:** Data files (`Data/`, `SUBJECT_Data/`, `Subject_Data_Segmented/`, `Saved_Peaks/`, `timegan_colab_data/`) and model weights (`Weights/`, `binary_focalloss.pt`) are **not tracked** in this repository. See the [Data](#data) section for details on how to obtain or generate them.

---

## Components

### 1. Data Acquisition (`data_aquisition/`)

A **PyQt5** application for real-time SCG signal capture from USB hardware (e.g., accelerometer via serial). Features live plotting with `pyqtgraph`, protocol management, and data export.

```bash
python -m data_aquisition
```

### 2. Deep Learning Training (`DL_Training/`)

Trains **HVDNet** — a multi-channel 1D-CNN with attention — to classify SCG signals.

- **Model**: `sCNN_Block`-based architecture with skip connections, batch norm, and spatial dropout. Processes X, Y, Z accelerometer channels independently, fuses them with multi-head attention.
- **Training modes**: Standard supervised, cross-validation (k-fold, leave-one-group-out), multi-label classification, fine-tuning from pretrained weights.
- **Augmentation**: Built-in **TimeGAN** integration for synthetic SCG segment generation (Conditional TimeGAN — GRU-based embedder/recovery/generator/discriminator).
- **GUI**: PyQt5 training dashboard with live loss/accuracy plots.

```bash
python -m DL_Training
```

### 3. Deep Learning Inference (`DL_Inference/`)

Loads a trained model checkpoint and runs inference on new patient data. Applies bandpass filtering (1–30 Hz), builds 3‑beat segments from R‑peak annotations, and classifies each segment via HVDNet. Produces a final prediction through majority voting.

```bash
python -m DL_Inference
```

### 4. Auxiliary Programs (`auxillary_programs/`)

- `ecg_ppg_analysis.py` — ECG/PPG signal analysis utilities
- `timegan_viewer.py` — Viewer for inspecting TimeGAN-generated synthetic segments
- `timegan_colab.ipynb` — Notebook version of TimeGAN training (Google Colab compatible)

---

## Data

This repository tracks **code only** — all data files and model weights are excluded via `.gitignore`.

The dataset consists of SCG recordings (accelerometer X, Y, Z channels) from **CP** (cerebral palsy) and **UP** (unaffected) subjects, along with ECG reference signals. To work with the project, you will need:

- **Cleaned CSVs**: `Data/Cleaned_CP-*.csv`, `Data/Cleaned_UP-*.csv`
- **ECG peaks (JSON)**: `Data/*-ECG.json`
- **Ground-truth labels**: `Data/ground_truth_labels.csv`
- **AO peak annotations**: `Saved_Peaks/*_AO_Peaks.json`
- **Trained weights**: `Weights/*.pt` (train your own via `python -m DL_Training`)

Place these files in the corresponding directories after cloning the repo.

---

## Installation

### Prerequisites
- Python 3.8+
- PyQt5 (for GUI applications)
- PyTorch 1.10+

### Setup

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/seismocardiography-thesis.git
cd seismocardiography-thesis

# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate   # macOS/Linux
# .venv\Scripts\activate    # Windows

# Install dependencies
pip install -r requirements.txt
```

---

## Usage

### Train a Model

```bash
python -m DL_Training
```

Launches the PyQt5 training GUI — load your data, configure hyperparameters (epochs, batch size, learning rate, k-fold CV), optionally enable TimeGAN augmentation, and train.

### Run Inference

```bash
python -m DL_Inference
```

Load a trained `.pt` checkpoint, select patient data, and run classification. The GUI shows per-segment probabilities, attention maps, and the final predicted class.

### Capture New Data

```bash
python -m data_aquisition
```

Connect your SCG hardware via USB, configure recording parameters, and capture data through the acquisition GUI.

---

## Model Architecture (HVDNet)

| Component           | Description                                      |
|---------------------|--------------------------------------------------|
| **sCNN_Block**      | 3× Conv1D + BN + ReLU + skip connection × 3     |
| **SCNN_Module**     | 3 stacked sCNN blocks with increasing filters    |
| **MultiHeadAttention** | Fuses X, Y, Z channel features                |
| **Classifier**      | Linear projection → softmax over N classes       |

Each SCG axis (X, Y, Z) is processed independently through a shared-weight `SCNN_Module`, then fused via multi-head attention before classification.

---

## TimeGAN Augmentation

The Conditional TimeGAN (`DL_Training/timegan.py`) was implemented for synthetic 3‑channel SCG segment generation. Architecture:

- **Embedder**: 2‑layer GRU → MLP (real → latent)
- **Recovery**: 2‑layer GRU → MLP (latent → reconstruction)
- **Generator**: 2‑layer GRU → MLP (noise + class → synthetic latent)
- **Discriminator**: 2‑layer GRU → MLP (latent + class → real/fake)

Loss combines reconstruction (MSE), unsupervised (BCE), and supervised (MSE next-step) terms.

> **⚠️ Note:** TimeGAN did **not** perform well for SCG signals in practice. SCG morphology is relatively simple/low-complexity compared to the kinds of time-series data TimeGAN was originally designed for (e.g., stock prices, patient monitoring records), which caused the generator to struggle to learn meaningful representations. The code is retained for reference and experimentation, but alternative augmentation methods (e.g., noise injection, scaling, warping) may be more suitable for SCG data.

---

## License

This project is developed for academic research purposes.
