"""
Utility functions for consistent patient-level data splitting.

Provides a single 80:10:10 (train:val:test) stratified split at the patient
level, ensuring that all segments from a given patient end up in the same
split.  The split is deterministic given a fixed ``random_state`` and can
be reused across initial training and hyperparameter tuning.
"""

import numpy as np
from sklearn.model_selection import train_test_split


def patient_train_val_test_split(
    patient_ids,
    labels,
    train_size=0.8,
    val_size=0.10,
    test_size=0.10,
    random_state=42,
):
    """Stratified three-way split at the patient level.

    Parameters
    ----------
    patient_ids : list-like of str
        One entry per segment, identifying which patient the segment
        belongs to.
    labels : list-like of int
        Per-segment class label.
    train_size, val_size, test_size : float
        Fraction of **patients** assigned to each split.  Must sum to 1.
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    train_idx : np.ndarray
        Indices (into the original arrays) for the training set.
    val_idx : np.ndarray
        Indices for the validation set.
    test_idx : np.ndarray
        Indices for the test set.

    Raises
    ------
    ValueError
        If any class has fewer than 2 patients, making stratified splits
        impossible.
    """
    sizes = np.array([train_size, val_size, test_size])
    if not np.isclose(sizes.sum(), 1.0):
        raise ValueError(f"train_size + val_size + test_size must sum to 1, got {sizes.sum()}")

    patient_ids = np.asarray(patient_ids)
    labels = np.asarray(labels)

    # --- Aggregate per-patient label (mode / most common) -------------------
    unique_patients = np.unique(patient_ids)
    patient_to_label = {}
    for pid in unique_patients:
        mask = patient_ids == pid
        pid_labels = labels[mask]
        # Use the most frequent label for this patient
        counts = np.bincount(pid_labels)
        patient_to_label[pid] = int(np.argmax(counts))

    patients = np.array(list(patient_to_label.keys()))
    patient_labels = np.array([patient_to_label[pid] for pid in patients])

    # --- Sanity checks ------------------------------------------------------
    n_patients = len(patients)
    unique_classes, class_freq = np.unique(patient_labels, return_counts=True)
    n_classes = len(unique_classes)

    if n_classes < 2:
        raise ValueError("Need at least two classes for a stratified split.")

    if np.min(class_freq) < 2:
        raise ValueError(
            "Each class needs at least 2 patients for a stratified split. "
            f"Class frequencies: {dict(zip(unique_classes, class_freq))}"
        )

    # Ensure the absolute test / val sizes are large enough for stratification
    min_test_patients = int(np.round(test_size * n_patients))
    min_val_patients = int(np.round(val_size * n_patients))
    if min_test_patients < n_classes:
        raise ValueError(
            f"Test set size ({min_test_patients} patients) must be >= "
            f"number of classes ({n_classes}). "
            f"Got test_size={test_size} with {n_patients} patients. "
            "Try increasing test_size or adding more patients."
        )
    if min_val_patients < n_classes:
        raise ValueError(
            f"Validation set size ({min_val_patients} patients) must be >= "
            f"number of classes ({n_classes}). "
            f"Got val_size={val_size} with {n_patients} patients. "
            "Try increasing val_size or adding more patients."
        )

    # --- Two-stage split: first carve off test, then split remaining --------
    # Stage 1: train_val  vs  test
    remaining_ratio = train_size + val_size  # e.g. 0.85
    test_frac = test_size                    # e.g. 0.10

    train_val_patients, test_patients = train_test_split(
        patients,
        test_size=test_frac,
        random_state=random_state,
        shuffle=True,
        stratify=patient_labels,
    )

    # Stage 2: train  vs  val  (from the remaining pool)
    # val_frac_relative = val_size / (train_size + val_size)
    val_frac_relative = val_size / remaining_ratio

    train_val_labels = np.array([patient_to_label[pid] for pid in train_val_patients])
    train_patients, val_patients = train_test_split(
        train_val_patients,
        test_size=val_frac_relative,
        random_state=random_state,
        shuffle=True,
        stratify=train_val_labels,
    )

    # --- Map patient IDs back to segment indices ----------------------------
    patient_to_indices = {}
    for idx, pid in enumerate(patient_ids):
        patient_to_indices.setdefault(pid, []).append(idx)

    train_idx = np.concatenate([patient_to_indices[pid] for pid in train_patients]).astype(int)
    val_idx = np.concatenate([patient_to_indices[pid] for pid in val_patients]).astype(int)
    test_idx = np.concatenate([patient_to_indices[pid] for pid in test_patients]).astype(int)

    return train_idx, val_idx, test_idx
