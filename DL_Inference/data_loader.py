import glob
import json
import os
import numpy as np
import pandas as pd
from scipy import signal
from .constants import LABEL_COLS, TARGET_FS


def time_str_to_seconds(t):
    h, m, s = t.split(':')
    return int(h) * 3600 + int(m) * 60 + float(s)


def get_original_fs(patient_id):
    if patient_id.startswith('UP-'):
        try:
            if 22 <= int(patient_id.split('-')[1]) <= 30:
                return 512
        except ValueError:
            pass
    return 256


# ── Task mapping for 3-class (AS-only, MR-only, Normal) ─────────────────────

def map_to_3class(label_row):
    ms = int(label_row.get("Moderate or greater MS", 0))
    mr = int(label_row.get("Moderate or greater MR", 0))
    ar = int(label_row.get("Moderate or greater AR", 0))
    as_val = int(label_row.get("Moderate or greater AS", 0))
    tr = int(label_row.get("Moderate or greater TR", 0))

    total = ms + mr + ar + as_val + tr
    if total == 0:
        return 2  # Normal
    if tr == 1 or ms == 1 or ar == 1:
        return None  # excluded
    if (as_val + mr) != 1:
        return None  # multiple or none
    if as_val == 1:
        return 0  # AS
    if mr == 1:
        return 1  # MR
    return None


def load_ground_truth(data_dir="Data"):
    path = os.path.join(data_dir, "ground_truth_labels.csv")
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return {row["Patient ID"]: row.to_dict() for _, row in df.iterrows()}


def labels_from_meta(meta):
    """Convert meta.json cardiac_conditions into the 5-label format matching ground_truth_labels.csv columns."""
    label_row = {col: 0 for col in LABEL_COLS}
    conditions = meta.get("cardiac_conditions") or []
    if isinstance(conditions, str):
        conditions = [conditions]
    for condition in conditions:
        if condition is None:
            continue
        norm = str(condition).strip()
        if not norm or norm.lower() == "normal":
            continue
        tokens = set(norm.upper().replace("-", " ").replace("/", " ").split())
        if "MS" in tokens or ("MITRAL" in tokens and "STENOSIS" in tokens):
            label_row["Moderate or greater MS"] = 1
        if "MR" in tokens or ("MITRAL" in tokens and "REGURGITATION" in tokens):
            label_row["Moderate or greater MR"] = 1
        if "AR" in tokens or ("AORTIC" in tokens and "REGURGITATION" in tokens):
            label_row["Moderate or greater AR"] = 1
        if "AS" in tokens or ("AORTIC" in tokens and "STENOSIS" in tokens):
            label_row["Moderate or greater AS"] = 1
        if "TR" in tokens or ("TRICUSPID" in tokens and "REGURGITATION" in tokens):
            label_row["Moderate or greater TR"] = 1
    return label_row


def load_segmented_labels(subject_dir):
    """Build labels_lookup for all segmented patients from their _meta.json files."""
    labels = {}
    for f in sorted(glob.glob(os.path.join(subject_dir, "**", "*_meta.json"), recursive=True)):
        pid = os.path.basename(f).replace("_meta.json", "")
        with open(f) as handle:
            meta = json.load(handle)
        labels[pid] = labels_from_meta(meta)
    return labels


# ── Dataset 1 (Cleaned) loader ──────────────────────────────────────────────

def load_cleaned_patient(patient_id, data_dir="Data"):
    csv_path = os.path.join(data_dir, f"Cleaned_{patient_id}.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing Cleaned_{patient_id}.csv")

    df = pd.read_csv(csv_path)
    fs_orig = get_original_fs(patient_id)

    scg_x = df['AccX'].to_numpy(dtype=float)
    scg_y = df['AccY'].to_numpy(dtype=float)
    scg_z = df['AccZ'].to_numpy(dtype=float)
    ecg = df['ECG'].to_numpy(dtype=float)

    if fs_orig == 512:
        n = len(scg_x) // 2
        scg_x = signal.resample(scg_x, n)
        scg_y = signal.resample(scg_y, n)
        scg_z = signal.resample(scg_z, n)
        ecg = signal.resample(ecg, n)

    sig_len = len(scg_x)

    json_path = os.path.join(data_dir, f"{patient_id}-ECG.json")
    peak_times = []
    if os.path.exists(json_path):
        with open(json_path) as f:
            data = json.load(f)
        peak_times = data.get("LARA_R_Peaks", list(data.values())[0] if data else [])

    peak_indices = [int(np.round(time_str_to_seconds(ts) * TARGET_FS)) for ts in peak_times]
    peak_indices = [idx for idx in peak_indices if 0 <= idx < sig_len]

    return {
        'signals': {'AccX': scg_x, 'AccY': scg_y, 'AccZ': scg_z, 'ECG': ecg},
        'fs': TARGET_FS, 'signal_length': sig_len,
        'r_peaks_indices': peak_indices, 'dataset': 'Cleaned',
    }


# ── Dataset 2 (Segmented) loader ────────────────────────────────────────────

def load_segmented_patient(patient_id, subject_dir):
    csv_matches = sorted(glob.glob(os.path.join(subject_dir, "**", f"{patient_id}.csv"), recursive=True))
    if not csv_matches:
        raise FileNotFoundError(f"No segmented CSV for {patient_id}")
    csv_path = csv_matches[0]

    meta_matches = sorted(glob.glob(os.path.join(subject_dir, "**", f"{patient_id}_meta.json"), recursive=True))
    meta = {}
    if meta_matches:
        with open(meta_matches[0]) as f:
            meta = json.load(f)

    ppg_matches = sorted(glob.glob(os.path.join(subject_dir, "**", f"{patient_id}-PPG.json"), recursive=True))
    ppg_peak_times = []
    if ppg_matches:
        with open(ppg_matches[0]) as f:
            ppg_peak_times = json.load(f).get("PPG_Peaks", [])

    df = pd.read_csv(csv_path, comment="#")
    mask = df["x_g"].notna()
    scg_x = df.loc[mask, "x_g"].to_numpy(dtype=np.float32)
    scg_y = df.loc[mask, "y_g"].to_numpy(dtype=np.float32)
    scg_z = df.loc[mask, "z_g"].to_numpy(dtype=np.float32)
    ppg_raw = df.loc[mask, "ppg_raw"].to_numpy(dtype=np.float32)

    orig_fs = int(meta.get("sample_rate_scg_hz", TARGET_FS))
    if orig_fs != TARGET_FS:
        n = int(round(len(scg_x) * TARGET_FS / float(orig_fs)))
        scg_x = signal.resample(scg_x, n)
        scg_y = signal.resample(scg_y, n)
        scg_z = signal.resample(scg_z, n)
        ppg_raw = signal.resample(ppg_raw, n)

    sig_len = len(scg_x)
    peak_indices = [int(np.round(time_str_to_seconds(ts) * TARGET_FS)) for ts in ppg_peak_times]
    peak_indices = [idx for idx in peak_indices if 0 <= idx < sig_len]

    return {
        'signals': {'AccX': scg_x, 'AccY': scg_y, 'AccZ': scg_z, 'ECG': ppg_raw},
        'fs': TARGET_FS, 'signal_length': sig_len,
        'r_peaks_indices': peak_indices, 'dataset': 'Segmented',
    }
