"""
Export pre-processed SCG segments as a compressed .npz archive for Kaggle.

Usage:
    python auxillary_programs/export_kaggle_dataset.py

The script:
  1. Loads ground-truth labels (Data/ground_truth_labels.csv + segmented metadata)
  2. Scans both Data/Cleaned_*.csv and Subject_Data_Segmented/**/*.csv for
     patient IDs and merges them into a unified list
  3. Filters to Task I (AS+MR) eligible patients (no balancing — class
     weights handle imbalance during training)
  4. For each patient (Cleaned CSV preferred, Segmented fallback):
     resamples to 256 Hz, loads annotation peaks (ECG R-peaks or PPG peaks),
     builds 3-beat segments, applies 1-30 Hz Butterworth filter, z-score
     normalises, pads/truncates each segment to 800 samples.
  5. Performs an 80:10:10 patient-level split
  6. Saves Data/kaggle_dataset.npz

Output keys in the .npz:
    x_train, y_train, z_train   (N_tr, 1, 800)
    labels_train                (N_tr,)  int64  {0=AS, 1=MR, 2=N}
    x_val, y_val, z_val         (N_val, 1, 800)
    labels_val
    x_test, y_test, z_test      (N_te, 1, 800)
    labels_test
    train_patient_ids / val_patient_ids / test_patient_ids
    class_names                 ["AS", "MR", "N"]
    fs                          256
    segment_length               800
"""

import json
import os
import glob
import numpy as np
import pandas as pd
from scipy import signal
from sklearn.model_selection import train_test_split

np.random.seed(42)

# ── Configuration ──────────────────────────────────────────────────────────
DATA_DIR = "Data"
SEGMENTED_DIR = "Subject_Data_Segmented"
SAVED_PEAKS_DIR = "Saved_Peaks"
TARGET_FS = 256
SEGMENT_LENGTH = 800
LOWCUT = 1.0
HIGHCUT = 30.0
FILTER_ORDER = 6
RANDOM_STATE = 42

TRAIN_SIZE = 0.8
VAL_SIZE = 0.10
TEST_SIZE = 0.10

OUTPUT_PATH = os.path.join(DATA_DIR, "kaggle_dataset.npz")


# ── Signal helpers ─────────────────────────────────────────────────────────

def get_original_fs(patient_id):
    """Return the native sampling rate for a patient ID."""
    if patient_id.startswith('UP-'):
        try:
            num = int(patient_id.split('-')[1])
            if 22 <= num <= 30:
                return 512
        except ValueError:
            pass
    return 256


def time_to_seconds(time_str):
    """Convert HH:MM:SS.ssss to total seconds."""
    h, m, s = time_str.split(':')
    return int(h) * 3600 + int(m) * 60 + float(s)


def butter_bandpass(lowcut, highcut, fs, order=6):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = signal.butter(order, [low, high], btype='band')
    return b, a


def apply_zero_phase_filter(data, fs, lowcut=1.0, highcut=30.0, order=6):
    """Zero-phase forward-backward IIR filter."""
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    return signal.filtfilt(b, a, data)


def zscore_normalize(values):
    values = np.asarray(values, dtype=np.float64)
    mean_val = np.mean(values)
    std_val = np.std(values)
    if std_val < 1e-12:
        return np.zeros_like(values)
    return (values - mean_val) / std_val


def pad_or_truncate(values, target_len=800):
    values = np.asarray(values, dtype=np.float64)
    if len(values) < target_len:
        return np.pad(values, (0, target_len - len(values)), mode='constant')
    if len(values) > target_len:
        return values[:target_len]
    return values


def _find_segmented_csv(patient_id):
    """Find a patient CSV inside Subject_Data_Segmented/ (recursive)."""
    pattern = os.path.join(SEGMENTED_DIR, "**", f"{patient_id}.csv")
    matches = sorted(glob.glob(pattern, recursive=True))
    return matches[0] if matches else None


def _find_segmented_ppg_json(patient_id):
    """Find a PPG peaks JSON inside Subject_Data_Segmented/."""
    pattern = os.path.join(SEGMENTED_DIR, "**", f"{patient_id}-PPG.json")
    matches = sorted(glob.glob(pattern, recursive=True))
    return matches[0] if matches else None


def _find_segmented_meta(patient_id):
    """Find a metadata JSON inside Subject_Data_Segmented/."""
    pattern = os.path.join(SEGMENTED_DIR, "**", f"{patient_id}_meta.json")
    matches = sorted(glob.glob(pattern, recursive=True))
    return matches[0] if matches else None


def _load_segmented_labels(patient_id):
    """Parse label row from segmented metadata JSON (cardiac_conditions field)."""
    meta_path = _find_segmented_meta(patient_id)
    if not meta_path:
        return None
    with open(meta_path, "r") as f:
        meta = json.load(f)
    conditions = meta.get("cardiac_conditions") or []
    if isinstance(conditions, str):
        conditions = [conditions]
    label_row = {
        "Moderate or greater MS": 0,
        "Moderate or greater MR": 0,
        "Moderate or greater AR": 0,
        "Moderate or greater AS": 0,
        "Moderate or greater TR": 0,
    }
    for cond in conditions:
        if cond is None:
            continue
        tokens = set(str(cond).strip().upper().replace("-", " ").replace("/", " ").split())
        if "MS" in tokens:
            label_row["Moderate or greater MS"] = 1
        if "MR" in tokens:
            label_row["Moderate or greater MR"] = 1
        if "AR" in tokens:
            label_row["Moderate or greater AR"] = 1
        if "AS" in tokens:
            label_row["Moderate or greater AS"] = 1
        if "TR" in tokens:
            label_row["Moderate or greater TR"] = 1
    return label_row


def build_rpeak_segments(peak_indices, signal_length):
    """Create 3-beat windows from P_i to P_{i+3}."""
    peak_indices = sorted(set(peak_indices))
    segments = []
    for i in range(len(peak_indices) - 3):
        start = peak_indices[i]
        end = peak_indices[i + 3] - 1
        if start < 0 or end >= signal_length:
            continue
        segments.append({
            'segment_id': i,
            'start_idx': start,
            'end_idx': end,
        })
    return segments


# ── Label mapping for Task I (AS+MR) ───────────────────────────────────────

def map_label_row_to_task_index(label_row):
    """
    Task I (AS+MR) mapping.

    Returns
    -------
    int or None
        0 = AS, 1 = MR, 2 = N (normal).
        None if the patient is excluded (multiple disease, or TR/MS/AR present).
    """
    ms = int(label_row.get("Moderate or greater MS", 0))
    mr = int(label_row.get("Moderate or greater MR", 0))
    ar = int(label_row.get("Moderate or greater AR", 0))
    as_val = int(label_row.get("Moderate or greater AS", 0))
    tr = int(label_row.get("Moderate or greater TR", 0))

    total_positive = ms + mr + ar + as_val + tr

    # Normal
    if total_positive == 0:
        return 2  # N

    # Exclude patients with TR, MS, or AR
    if tr == 1 or ms == 1 or ar == 1:
        return None

    # Must have exactly one of AS or MR
    if (as_val + mr) != 1:
        return None

    if as_val == 1:
        return 0  # AS
    if mr == 1:
        return 1  # MR
    return None


# ── Patient-level split ────────────────────────────────────────────────────

def patient_train_val_test_split(patient_ids, labels,
                                 train_size=0.8, val_size=0.10, test_size=0.10,
                                 random_state=42):
    """
    Stratified three-way split at the patient level.

    Returns (train_idx, val_idx, test_idx) as numpy arrays of segment indices.
    """
    sizes = np.array([train_size, val_size, test_size])
    if not np.isclose(sizes.sum(), 1.0):
        raise ValueError(f"Fractions must sum to 1, got {sizes.sum()}")

    patient_ids = np.asarray(patient_ids)
    labels = np.asarray(labels)

    # Per-patient label (most frequent)
    unique_patients = np.unique(patient_ids)
    patient_to_label = {}
    for pid in unique_patients:
        mask = patient_ids == pid
        pid_labels = labels[mask]
        counts = np.bincount(pid_labels)
        patient_to_label[pid] = int(np.argmax(counts))

    patients = np.array(list(patient_to_label.keys()))
    patient_labels = np.array([patient_to_label[pid] for pid in patients])
    n_patients = len(patients)

    unique_classes, class_freq = np.unique(patient_labels, return_counts=True)
    n_classes = len(unique_classes)

    if n_classes < 2:
        raise ValueError("Need at least two classes.")

    min_test = int(np.round(test_size * n_patients))
    min_val = int(np.round(val_size * n_patients))

    # Determine whether we can use stratification
    can_stratify = True
    if np.min(class_freq) < 2:
        can_stratify = False
    if min_test < n_classes or min_val < n_classes:
        can_stratify = False

    stratify_arg = patient_labels if can_stratify else None
    if not can_stratify:
        warn = (
            f"Patient count ({n_patients}) too low for stratified "
            f"{train_size:.0%}:{val_size:.0%}:{test_size:.0%} split "
            f"across {n_classes} classes. Falling back to random split."
        )
        print(f"  [WARN] {warn}")

    remaining_ratio = train_size + val_size
    val_frac_relative = val_size / remaining_ratio

    tv_patients, test_patients = train_test_split(
        patients, test_size=test_size, random_state=random_state,
        shuffle=True, stratify=stratify_arg,
    )

    if can_stratify:
        tv_stratify = np.array([patient_to_label[pid] for pid in tv_patients])
    else:
        tv_stratify = None

    train_patients, val_patients = train_test_split(
        tv_patients, test_size=val_frac_relative, random_state=random_state,
        shuffle=True, stratify=tv_stratify,
    )

    # Map back to segment indices
    patient_to_indices = {}
    for idx, pid in enumerate(patient_ids):
        patient_to_indices.setdefault(pid, []).append(idx)

    train_idx = np.concatenate([patient_to_indices[p] for p in train_patients]).astype(int)
    val_idx   = np.concatenate([patient_to_indices[p] for p in val_patients]).astype(int)
    test_idx  = np.concatenate([patient_to_indices[p] for p in test_patients]).astype(int)

    return train_idx, val_idx, test_idx


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Kaggle Dataset Export")
    print("=" * 60)

    # 1. Load ground-truth labels -------------------------------------------
    labels_path = os.path.join(DATA_DIR, "ground_truth_labels.csv")
    label_lookup = {}
    if os.path.exists(labels_path):
        df_labels = pd.read_csv(labels_path, sep=",")
        df_labels.columns = df_labels.columns.str.strip()
        label_lookup = {row["Patient ID"]: row.to_dict() for _, row in df_labels.iterrows()}
    print(f"[1/6] Loaded {len(label_lookup)} label rows from ground_truth_labels.csv")

    # 2. Scan ALL data sources for patient IDs ------------------------------
    # Source A: Cleaned CSVs in Data/
    cleaned_paths = sorted(glob.glob(os.path.join(DATA_DIR, "Cleaned_*.csv")))
    ids_from_cleaned = set()
    for path in cleaned_paths:
        pid = os.path.basename(path).replace("Cleaned_", "").replace(".csv", "")
        ids_from_cleaned.add(pid)

    # Source B: Segmented CSVs in Subject_Data_Segmented/
    seg_csv_pattern = os.path.join(SEGMENTED_DIR, "**", "*.csv")
    seg_paths = sorted(glob.glob(seg_csv_pattern, recursive=True))
    ids_from_segmented = set()
    for path in seg_paths:
        fname = os.path.basename(path)
        if fname.endswith("_meta.json") or fname.endswith("-PPG.json"):
            continue
        pid = os.path.splitext(fname)[0]
        ids_from_segmented.add(pid)

    all_ids = ids_from_cleaned | ids_from_segmented
    print(f"[2/6] Found {len(ids_from_cleaned)} cleaned + {len(ids_from_segmented)} "
          f"segmented = {len(all_ids)} unique patient IDs")

    # 3. Determine eligibility & build final patient list --------------------
    #    For each patient, use the best available label row.
    def _get_label_row(pid):
        # Try ground-truth CSV first, then segmented metadata
        row = label_lookup.get(pid)
        if row is not None:
            return row
        seg_row = _load_segmented_labels(pid)
        if seg_row is not None:
            return seg_row
        return None

    eligible = []
    for pid in sorted(all_ids):
        label_row = _get_label_row(pid)
        if label_row is None:
            continue
        if map_label_row_to_task_index(label_row) is not None:
            eligible.append((pid, label_row))

    print(f"[3/6] Eligible for Task I: {len(eligible)} patients "
          f"(using all — class imbalance handled via weighted loss in training)")

    # 4. Process each patient -----------------------------------------------
    x_segments = []
    y_segments = []
    z_segments = []
    seg_labels = []
    seg_pids = []

    skipped_no_data = 0
    skipped_no_peaks = 0
    skipped_no_segments = 0
    skipped_errors = 0

    for patient_id, label_row in eligible:
        try:
            label = map_label_row_to_task_index(label_row)
            data_source = None

            # ── Try Cleaned CSV first ──────────────────────────────────────
            cleaned_path = os.path.join(DATA_DIR, f"Cleaned_{patient_id}.csv")
            if not os.path.exists(cleaned_path):
                cleaned_path = os.path.join(DATA_DIR, f"Cleaned_{patient_id}.csv")

            if os.path.exists(cleaned_path):
                data_source = "cleaned"
                df = pd.read_csv(cleaned_path, sep=',')
                scg_x = df['AccX'].values.astype(np.float64)
                scg_y = df['AccY'].values.astype(np.float64)
                scg_z = df['AccZ'].values.astype(np.float64)

                orig_fs = get_original_fs(patient_id)
                if orig_fs == 512:
                    new_len = len(scg_x) // 2
                    scg_x = signal.resample(scg_x, new_len)
                    scg_y = signal.resample(scg_y, new_len)
                    scg_z = signal.resample(scg_z, new_len)

                signal_length = len(scg_x)

                # ECG R-peaks
                json_path = os.path.join(DATA_DIR, f"{patient_id}-ECG.json")
                if not os.path.exists(json_path):
                    skipped_no_peaks += 1
                    continue
                with open(json_path, 'r') as f:
                    peak_data = json.load(f)
                time_strs = peak_data.get('LARA_R_Peaks', [])
                if not time_strs:
                    skipped_no_peaks += 1
                    continue
                peak_indices = [int(np.round(time_to_seconds(ts) * TARGET_FS)) for ts in time_strs]
                peak_indices = [i for i in peak_indices if 0 <= i < signal_length]

            else:
                # ── Fall back to Subject_Data_Segmented ────────────────────
                seg_csv = _find_segmented_csv(patient_id)
                if seg_csv is None:
                    skipped_no_data += 1
                    continue
                data_source = "segmented"
                df = pd.read_csv(seg_csv, comment='#')
                scg_x = df['x_g'].values.astype(np.float64)
                scg_y = df['y_g'].values.astype(np.float64)
                scg_z = df['z_g'].values.astype(np.float64)

                # Get sample rate from metadata
                meta = _load_segmented_labels(patient_id) or {}
                meta_path = _find_segmented_meta(patient_id)
                if meta_path:
                    with open(meta_path, 'r') as f:
                        meta_full = json.load(f)
                    orig_fs = int(meta_full.get("sample_rate_scg_hz", TARGET_FS))
                else:
                    orig_fs = TARGET_FS

                if orig_fs != TARGET_FS:
                    new_len = int(round(len(scg_x) * TARGET_FS / float(orig_fs)))
                    scg_x = signal.resample(scg_x, new_len)
                    scg_y = signal.resample(scg_y, new_len)
                    scg_z = signal.resample(scg_z, new_len)

                signal_length = len(scg_x)

                # PPG peaks
                ppg_json = _find_segmented_ppg_json(patient_id)
                if ppg_json is None:
                    skipped_no_peaks += 1
                    continue
                with open(ppg_json, 'r') as f:
                    peak_data = json.load(f)
                time_strs = peak_data.get('PPG_Peaks', [])
                if not time_strs:
                    skipped_no_peaks += 1
                    continue
                peak_indices = [int(np.round(time_to_seconds(ts) * TARGET_FS)) for ts in time_strs]
                peak_indices = [i for i in peak_indices if 0 <= i < signal_length]

            # ── Build 3-beat segments ──────────────────────────────────────
            segments = build_rpeak_segments(peak_indices, signal_length)
            if not segments:
                skipped_no_segments += 1
                continue

            # Apply filter once per patient
            filtered_x = apply_zero_phase_filter(scg_x, TARGET_FS, LOWCUT, HIGHCUT, FILTER_ORDER)
            filtered_y = apply_zero_phase_filter(scg_y, TARGET_FS, LOWCUT, HIGHCUT, FILTER_ORDER)
            filtered_z = apply_zero_phase_filter(scg_z, TARGET_FS, LOWCUT, HIGHCUT, FILTER_ORDER)

            for seg in segments:
                s, e = seg['start_idx'], seg['end_idx']
                sx = pad_or_truncate(zscore_normalize(filtered_x[s:e]), SEGMENT_LENGTH)
                sy = pad_or_truncate(zscore_normalize(filtered_y[s:e]), SEGMENT_LENGTH)
                sz = pad_or_truncate(zscore_normalize(filtered_z[s:e]), SEGMENT_LENGTH)
                x_segments.append(sx.reshape(1, SEGMENT_LENGTH))
                y_segments.append(sy.reshape(1, SEGMENT_LENGTH))
                z_segments.append(sz.reshape(1, SEGMENT_LENGTH))
                seg_labels.append(label)
                seg_pids.append(patient_id)

        except Exception as e:
            skipped_errors += 1
            print(f"  [WARN] Error processing {patient_id}: {e}")

    print(f"[4/6] Processed: {len(seg_labels)} segments from {len(set(seg_pids))} patients")
    print(f"       Skipped: {skipped_no_data} no data, "
          f"{skipped_no_peaks} no peaks, "
          f"{skipped_no_segments} no segments, "
          f"{skipped_errors} errors")

    # 5. Patient-level 80:10:10 split ---------------------------------------
    x_tensor = np.stack(x_segments, axis=0).astype(np.float32)
    y_tensor = np.stack(y_segments, axis=0).astype(np.float32)
    z_tensor = np.stack(z_segments, axis=0).astype(np.float32)
    labels_arr = np.array(seg_labels, dtype=np.int64)

    train_idx, val_idx, test_idx = patient_train_val_test_split(
        seg_pids, seg_labels,
        train_size=TRAIN_SIZE, val_size=VAL_SIZE, test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    print(f"[5/6] Split: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")

    # Build output dict
    out = {
        'x_train': x_tensor[train_idx],
        'y_train': y_tensor[train_idx],
        'z_train': z_tensor[train_idx],
        'labels_train': labels_arr[train_idx],
        'x_val': x_tensor[val_idx],
        'y_val': y_tensor[val_idx],
        'z_val': z_tensor[val_idx],
        'labels_val': labels_arr[val_idx],
        'x_test': x_tensor[test_idx],
        'y_test': y_tensor[test_idx],
        'z_test': z_tensor[test_idx],
        'labels_test': labels_arr[test_idx],
        'train_patient_ids': np.array([seg_pids[i] for i in train_idx], dtype=object),
        'val_patient_ids':   np.array([seg_pids[i] for i in val_idx], dtype=object),
        'test_patient_ids':  np.array([seg_pids[i] for i in test_idx], dtype=object),
        'class_names': np.array(["AS", "MR", "N"], dtype=object),
        'fs': np.array([TARGET_FS]),
        'segment_length': np.array([SEGMENT_LENGTH]),
    }

    # 6. Save ---------------------------------------------------------------
    np.savez_compressed(OUTPUT_PATH, **out)
    print(f"[6/6] Saved to {OUTPUT_PATH}")
    print(f"     Size: {os.path.getsize(OUTPUT_PATH) / 1e6:.1f} MB")

    # Verify
    for split_name in ('train', 'val', 'test'):
        lbls = out[f'labels_{split_name}']
        counts = np.bincount(lbls, minlength=3)
        print(f"     {split_name}: {len(lbls)} samples, "
              f"AS={counts[0]}, MR={counts[1]}, N={counts[2]}, "
              f"patients={len(np.unique(out[f'{split_name}_patient_ids']))}")

    print("Done.")


if __name__ == "__main__":
    main()
