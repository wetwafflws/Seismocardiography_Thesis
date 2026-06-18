import os
import threading
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import KFold, train_test_split, StratifiedKFold, LeaveOneGroupOut
from PyQt5.QtCore import QThread, pyqtSignal

from .model import HVDNet
from .utils import get_best_torch_device, move_tensor_to_device


class TrainingWorker(QThread):
    epoch_update = pyqtSignal(int, int, float, float, float, float, float, float)
    log_update = pyqtSignal(str)
    test_update = pyqtSignal(float, float)
    finished_update = pyqtSignal(object)
    error_update = pyqtSignal(str)

    def __init__(self, x_tensor, y_tensor, z_tensor, label_tensor, num_classes=5, d=32,
                 num_epochs=100, batch_size=64, learning_rate=0.0003, weight_decay=0.01,
                 test_size=0.2, n_splits=5, random_state=42, multi_label=False,
                 patient_ids=None, cv_mode="Patient-level (80:10:10)", use_augmentation=True,
                 oversample_minority=False, class_names=None, fine_tune=False, 
                 pretrained_state_dict=None, parent=None,
                 use_timegan=False, timegan_checkpoint_path="",
                 skip_splitting=False, train_indices=None, val_indices=None,
                 test_indices=None):
        super().__init__(parent)
        self.fine_tune = fine_tune
        self.pretrained_state_dict = pretrained_state_dict
        self.oversample_minority = oversample_minority
        self.use_timegan = use_timegan
        self.timegan_checkpoint_path = timegan_checkpoint_path
        self.timegan_model = None
        self.skip_splitting = skip_splitting
        self.train_indices = train_indices
        self.val_indices = val_indices
        self.test_indices = test_indices
        self.x_tensor = x_tensor
        self.y_tensor = y_tensor
        self.z_tensor = z_tensor
        self.label_tensor = label_tensor
        self.num_classes = num_classes
        self.d = d
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.test_size = test_size
        self.n_splits = n_splits
        self.random_state = random_state
        self.multi_label = multi_label
        self.patient_ids = patient_ids
        self.cv_mode = cv_mode
        self.use_augmentation = use_augmentation
        self.class_names = class_names
        self._pause_event = threading.Event()
        self._pause_event.set()
        self.patience = 15
        self.early_stop_counter = 0
        self.best_val_loss_fold = float('inf')

    def pause_training(self):
        self._pause_event.clear()

    def resume_training(self):
        self._pause_event.set()

    def wait_if_paused(self):
        self._pause_event.wait()

    def compute_class_weights(self, labels_np):
        class_counts = np.bincount(labels_np, minlength=self.num_classes)
        total = class_counts.sum()
        weights = np.zeros(self.num_classes, dtype=np.float32)
        for i, count in enumerate(class_counts):
            if count > 0:
                weights[i] = total / (self.num_classes * count)
            else:
                weights[i] = 0.0
        return torch.tensor(weights, dtype=torch.float32), class_counts

    def evaluate_loader(self, model, criterion, loader, device):
        model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for batch_x, batch_y, batch_z, labels in loader:
                batch_x = move_tensor_to_device(batch_x, device)
                batch_y = move_tensor_to_device(batch_y, device)
                batch_z = move_tensor_to_device(batch_z, device)
                labels = move_tensor_to_device(labels, device)
                if self.multi_label:
                    labels = labels.float()

                logits, _ = model(batch_x, batch_y, batch_z)
                loss = criterion(logits, labels)

                batch_weight = labels.numel() if self.multi_label else labels.size(0)
                running_loss += loss.item() * batch_weight
                if self.multi_label:
                    pred = (logits > 0.0).float()
                    total += labels.numel()
                    correct += (pred == labels).float().sum().item()
                else:
                    pred = torch.argmax(logits, dim=1)
                    total += labels.size(0)
                    correct += (pred == labels).sum().item()

        return running_loss / max(total, 1), 100.0 * correct / max(total, 1)

    def run(self):
        try:
            device = get_best_torch_device()
            self.log_update.emit(f"Training on device: {device}")
            self.log_update.emit(f"Epochs: {self.num_epochs}, Batch Size: {self.batch_size}")
            total_epoch_steps = self.n_splits * self.num_epochs
            completed_epoch_steps = 0
            epoch_durations = []

            def compute_stratified_split_size(total_count, num_classes, base_test_size):
                if base_test_size < 1:
                    desired = int(round(base_test_size * total_count))
                else:
                    desired = int(base_test_size)
                desired = max(desired, num_classes)
                max_allowed = total_count - num_classes
                if max_allowed < num_classes:
                    raise RuntimeError(
                        "Need at least 2 patients per class for stratified train/test split."
                    )
                return min(desired, max_allowed)

            labels_np = self.label_tensor.cpu().numpy()
            all_indices = np.arange(len(labels_np))

            # ── Pre-computed split mode ──
            if self.skip_splitting:
                train_idx = self.train_indices
                val_idx = self.val_indices
                test_idx = self.test_indices
                is_patient_level = True
                self.log_update.emit(
                    f"Using pre-computed split: train={len(train_idx)}, "
                    f"val={len(val_idx)}, test={len(test_idx)}"
                )
            else:
                is_patient_level = self.cv_mode in ("Patient-level (80:10:10)", "Patient-level K-Fold")
            
            if self.skip_splitting:
                pass  # skip all splitting logic below
            elif self.cv_mode == "Train on All (No CV)":
                train_idx = all_indices
                test_idx = np.array([], dtype=int)
                splitter = None
            elif is_patient_level:
                if self.multi_label:
                    raise RuntimeError("Patient-level splitting is not supported for Task III.")
                if self.patient_ids is None:
                    raise RuntimeError("Patient IDs are required for patient-level splitting.")

                patient_ids_np = np.asarray(self.patient_ids)
                if len(patient_ids_np) != len(labels_np):
                    raise RuntimeError("Patient IDs length does not match label tensor length.")

                patient_to_label = {}
                patient_to_indices = {}
                for idx, patient_id in enumerate(patient_ids_np):
                    if patient_id not in patient_to_indices:
                        patient_to_indices[patient_id] = []
                    patient_to_indices[patient_id].append(idx)
                    if patient_id not in patient_to_label:
                        patient_to_label[patient_id] = int(labels_np[idx])

                patients = np.array(list(patient_to_label.keys()))
                patient_labels = np.array([patient_to_label[pid] for pid in patients])
                class_name_map = self.class_names or [str(i) for i in range(self.num_classes)]
                unique_patients, patient_counts = np.unique(patient_labels, return_counts=True)
                patient_class_counts = {
                    class_name_map[int(label)]: int(count)
                    for label, count in zip(unique_patients, patient_counts)
                }
                self.log_update.emit(
                    f"Patient-level class counts (all patients): {patient_class_counts}"
                )

                if self.cv_mode == "Leave-One-Subject-Out (LOSO)":
                    train_patients = patients
                    test_patients = np.array([])
                    self.n_splits = len(patients)
                    self.log_update.emit(f"LOSO active. Total folds: {self.n_splits}")
                else:
                    unique_classes, class_freq = np.unique(patient_labels, return_counts=True)
                    if len(unique_classes) < 2:
                        raise RuntimeError("Need at least two classes for patient-level stratified split.")
                        
                    stratify_labels = patient_labels
                    if np.min(class_freq) < 2:
                        self.log_update.emit("[WARNING] A class has < 2 patients. Falling back to non-stratified random split.")
                        stratify_labels = None

                    test_size_val = self.test_size if self.test_size < 1 else int(self.test_size)
                    train_patients, test_patients = train_test_split(
                        patients,
                        test_size=test_size_val,
                        random_state=self.random_state,
                        shuffle=True,
                        stratify=stratify_labels,
                    )

                train_patient_labels = np.array([patient_to_label[pid] for pid in train_patients])
                unique_train_labels, train_patient_counts = np.unique(train_patient_labels, return_counts=True)
                train_class_counts = {
                    class_name_map[int(label)]: int(count)
                    for label, count in zip(unique_train_labels, train_patient_counts)
                }
                self.log_update.emit(
                    f"Patient-level class counts (train split): {train_class_counts}"
                )
                
                if self.cv_mode != "Leave-One-Subject-Out (LOSO)":
                    unique_train, train_freq = np.unique(train_patient_labels, return_counts=True)
                    if self.n_splits <= 1:
                        if np.min(train_freq) < 2:
                            self.log_update.emit("[WARNING] A training class has < 2 patients. Falling back to non-stratified validation checks.")
                    elif np.min(train_freq) < self.n_splits:
                        underfilled = {
                            class_name_map[int(label)]: int(count)
                            for label, count in zip(unique_train, train_freq)
                            if count < self.n_splits
                        }
                        raise RuntimeError(
                            f"Need at least {self.n_splits} patients per class in training split for StratifiedKFold. "
                            f"Minimum class count is {np.min(train_freq)}. "
                            f"Classes below threshold: {underfilled}."
                        )

                train_idx = np.concatenate([patient_to_indices[pid] for pid in train_patients]).astype(int)
                if len(test_patients) > 0:
                    test_idx = np.concatenate([patient_to_indices[pid] for pid in test_patients]).astype(int)
                else:
                    test_idx = np.array([], dtype=int)
                splitter = None
            elif self.multi_label:
                if len(labels_np) < 2:
                    raise RuntimeError("Need at least two samples for train/test split.")
                train_idx, test_idx = train_test_split(
                    all_indices,
                    test_size=self.test_size,
                    random_state=self.random_state,
                    shuffle=True,
                )
                train_labels = labels_np[train_idx]
                if len(train_idx) < self.n_splits:
                    raise RuntimeError(
                        f"Need at least {self.n_splits} samples for KFold cross validation."
                    )
                splitter = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
            else:
                unique_classes, class_freq = np.unique(labels_np, return_counts=True)
                if len(unique_classes) < 2:
                    raise RuntimeError("Need at least two classes for stratified train/test split.")
                if np.min(class_freq) < 2:
                    raise RuntimeError("At least one class has fewer than 2 samples; cannot perform stratified 80/20 split.")

                train_idx, test_idx = train_test_split(
                    all_indices,
                    test_size=self.test_size,
                    random_state=self.random_state,
                    shuffle=True,
                    stratify=labels_np,
                )

                train_labels = labels_np[train_idx]
                unique_train, train_freq = np.unique(train_labels, return_counts=True)
                if np.min(train_freq) < self.n_splits:
                    raise RuntimeError(
                        f"Need at least {self.n_splits} samples per class in training split for StratifiedKFold. "
                        f"Minimum class count is {np.min(train_freq)}."
                    )
                splitter = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)

            if is_patient_level:
                train_patient_count = len(np.unique(np.asarray(self.patient_ids)[train_idx]))
                test_patient_count = len(np.unique(np.asarray(self.patient_ids)[test_idx])) if len(test_idx) > 0 else 0
                self.log_update.emit(
                    f"split done (patient-level): train={len(train_idx)} samples ({train_patient_count} patients), "
                    f"test={len(test_idx)} samples ({test_patient_count} patients)"
                )
            else:
                self.log_update.emit(f"80/20 split done: train={len(train_idx)} samples, test={len(test_idx)} samples")

            if len(test_idx) > 0:
                x_test = self.x_tensor[test_idx]
                y_test = self.y_tensor[test_idx]
                z_test = self.z_tensor[test_idx]
                label_test = self.label_tensor[test_idx]
                test_loader = DataLoader(
                    TensorDataset(x_test, y_test, z_test, label_test),
                    batch_size=self.batch_size,
                    shuffle=False,
                )
            else:
                test_loader = None
                x_test = self.x_tensor[:0]
                y_test = self.y_tensor[:0]
                z_test = self.z_tensor[:0]
                label_test = self.label_tensor[:0]

            best_val_loss = float('inf')
            best_fold = -1
            best_state_dict = None

            # ── TimeGAN: load pre-trained checkpoint (trained on Colab) ──
            if self.use_timegan and not self.multi_label and len(train_idx) > 0:
                try:
                    from .timegan import generate_samples, load_timegan_checkpoint
                    cpu_device = torch.device("cpu")
                    ckpt_path = getattr(self, 'timegan_checkpoint_path', "") or ""

                    if ckpt_path and os.path.exists(ckpt_path):
                        self.log_update.emit(f"[TIMEGAN] Loading checkpoint from {ckpt_path}...")
                        timegan_model, _ = load_timegan_checkpoint(ckpt_path, device=cpu_device)
                        self.timegan_model = timegan_model
                        self.log_update.emit("[TIMEGAN] Checkpoint loaded. Ready for per-fold generation.")
                    else:
                        self.log_update.emit(
                            "[TIMEGAN] No checkpoint found. TimeGAN disabled. "
                            "Use 'Export for Colab' to train on Google Colab with CUDA."
                        )
                        self.use_timegan = False
                        self.timegan_model = None
                except Exception as tg_exc:
                    self.log_update.emit(f"[TIMEGAN] Error loading checkpoint: {tg_exc}. Disabling.")
                    self.use_timegan = False
                    self.timegan_model = None

            if self.skip_splitting:
                # Single fold using pre-computed train/val split
                split_iter = [(train_idx, val_idx)]
            elif self.cv_mode == "Train on All (No CV)":
                split_iter = [(np.arange(len(train_idx)), np.array([], dtype=int))]
            elif is_patient_level:
                patient_ids_np = np.asarray(self.patient_ids)
                patient_to_indices = {}
                for idx, patient_id in enumerate(patient_ids_np):
                    patient_to_indices.setdefault(patient_id, []).append(idx)
                train_patients = np.unique(patient_ids_np[train_idx])
                train_patient_labels = np.array([int(labels_np[patient_ids_np == pid][0]) for pid in train_patients])

                if self.cv_mode == "Leave-One-Subject-Out (LOSO)":
                    splitter = LeaveOneGroupOut()
                    split_iter = splitter.split(train_patients, train_patient_labels, groups=train_patients)
                elif self.n_splits <= 1:
                    stratify_val_labels = train_patient_labels
                    _, train_val_freq = np.unique(train_patient_labels, return_counts=True)
                    if np.min(train_val_freq) < 2:
                        self.log_update.emit("[WARNING] A training class has < 2 patients. Falling back to non-stratified val split.")
                        stratify_val_labels = None
                        
                    val_size = self.test_size if self.test_size < 1 else int(self.test_size)
                    fold_train_patients, fold_val_patients = train_test_split(
                        train_patients,
                        test_size=val_size,
                        random_state=self.random_state,
                        shuffle=True,
                        stratify=stratify_val_labels,
                    )
                    split_iter = [(fold_train_patients, fold_val_patients)]
                else:
                    splitter = StratifiedKFold(
                        n_splits=self.n_splits,
                        shuffle=True,
                        random_state=self.random_state,
                    )
                    split_iter = splitter.split(train_patients, train_patient_labels)
            else:
                split_iter = splitter.split(train_idx, train_labels)

            for fold_idx, (fold_train_rel, fold_val_rel) in enumerate(split_iter, start=1):
                self.wait_if_paused()
                if self.skip_splitting:
                    # Pre-computed indices — already segment-level
                    fold_train_idx = fold_train_rel
                    fold_val_idx = fold_val_rel
                elif is_patient_level:
                    if self.n_splits <= 1 and self.cv_mode != "Leave-One-Subject-Out (LOSO)":
                        fold_train_patients = fold_train_rel
                        fold_val_patients = fold_val_rel
                    else:
                        fold_train_patients = train_patients[fold_train_rel]
                        fold_val_patients = train_patients[fold_val_rel]
                    fold_train_idx = np.concatenate(
                        [patient_to_indices[pid] for pid in fold_train_patients]
                    ).astype(int)
                    fold_val_idx = np.concatenate(
                        [patient_to_indices[pid] for pid in fold_val_patients]
                    ).astype(int)
                else:
                    fold_train_idx = train_idx[fold_train_rel]
                    fold_val_idx = train_idx[fold_val_rel]

                x_train = self.x_tensor[fold_train_idx]
                y_train = self.y_tensor[fold_train_idx]
                z_train = self.z_tensor[fold_train_idx]
                label_train = self.label_tensor[fold_train_idx]

                # ── TimeGAN per-fold synthetic generation ──
                if self.use_timegan and self.timegan_model is not None and not self.multi_label:
                    try:
                        train_counts_tg = np.bincount(
                            label_train.cpu().numpy(), minlength=self.num_classes
                        )
                        max_count_tg = train_counts_tg.max()
                        tg_synthetic_x = []
                        tg_synthetic_y = []
                        tg_synthetic_z = []
                        tg_synthetic_labels = []

                        for class_idx_tg, count_tg in enumerate(train_counts_tg):
                            if 0 < count_tg < max_count_tg:
                                num_to_gen = max_count_tg - count_tg
                                gen_segments = generate_samples(
                                    self.timegan_model,
                                    num_to_gen,
                                    class_idx_tg,
                                    self.timegan_model.num_classes,
                                )  # (num_to_gen, 3, 800) — model on CPU

                                tg_synthetic_x.append(gen_segments[:, 0:1, :])
                                tg_synthetic_y.append(gen_segments[:, 1:2, :])
                                tg_synthetic_z.append(gen_segments[:, 2:3, :])
                                tg_synthetic_labels.append(
                                    torch.full((num_to_gen,), class_idx_tg, dtype=torch.long, device="cpu")
                                )

                        if tg_synthetic_x:
                            x_train = torch.cat([x_train] + tg_synthetic_x, dim=0)
                            y_train = torch.cat([y_train] + tg_synthetic_y, dim=0)
                            z_train = torch.cat([z_train] + tg_synthetic_z, dim=0)
                            label_train = torch.cat([label_train] + tg_synthetic_labels, dim=0)

                            total_gen = sum(len(t) for t in tg_synthetic_labels)
                            class_name_map_tg = self.class_names or [str(i) for i in range(self.num_classes)]
                            added_str_tg = ', '.join(
                                f'{class_name_map_tg[ci]}={max_count_tg - train_counts_tg[ci]}'
                                for ci in range(self.num_classes)
                                if 0 < train_counts_tg[ci] < max_count_tg
                            )
                            new_counts_tg = np.bincount(
                                label_train.cpu().numpy(), minlength=self.num_classes
                            )
                            new_counts_str_tg = ', '.join(
                                f'{class_name_map_tg[i]}={new_counts_tg[i]}'
                                for i in range(self.num_classes)
                            )
                            self.log_update.emit(
                                f" > TimeGAN generated {total_gen} segments: "
                                f"{added_str_tg} | New counts: [{new_counts_str_tg}]"
                            )
                    except Exception as tg_fold_exc:
                        self.log_update.emit(
                            f"[WARN] TimeGAN per-fold generation failed (fold {fold_idx}): {tg_fold_exc}"
                        )

                if self.oversample_minority and not self.multi_label:
                    train_counts = np.bincount(label_train.cpu().numpy())
                    if len(train_counts) > 0:
                        max_count = train_counts.max()
                        oversampled_x = [x_train]
                        oversampled_y = [y_train]
                        oversampled_z = [z_train]
                        oversampled_labels = [label_train]

                        class_name_map = self.class_names or [str(i) for i in range(self.num_classes)]
                        added_per_class = {}
                        for class_idx, count in enumerate(train_counts):
                            if 0 < count < max_count:
                                num_samples_needed = max_count - count
                                class_indices = (label_train == class_idx).nonzero(as_tuple=True)[0]
                                sampled_indices = class_indices[torch.randint(0, len(class_indices), (num_samples_needed,))]

                                oversampled_x.append(x_train[sampled_indices])
                                oversampled_y.append(y_train[sampled_indices])
                                oversampled_z.append(z_train[sampled_indices])
                                oversampled_labels.append(label_train[sampled_indices])
                                added_per_class[class_name_map[class_idx]] = int(num_samples_needed)

                        x_train = torch.cat(oversampled_x, dim=0)
                        y_train = torch.cat(oversampled_y, dim=0)
                        z_train = torch.cat(oversampled_z, dim=0)
                        label_train = torch.cat(oversampled_labels, dim=0)

                        if added_per_class:
                            added_str = ', '.join(f'{cls}=+{n}' for cls, n in added_per_class.items())
                            new_counts = np.bincount(label_train.cpu().numpy(), minlength=self.num_classes)
                            new_counts_str = ', '.join(
                                f'{class_name_map[i]}={new_counts[i]}'
                                for i in range(len(train_counts))
                            )
                            self.log_update.emit(
                                f" > Oversampling: {added_str} | New counts: [{new_counts_str}]"
                            )

                x_val = self.x_tensor[fold_val_idx]
                y_val = self.y_tensor[fold_val_idx]
                z_val = self.z_tensor[fold_val_idx]
                label_val = self.label_tensor[fold_val_idx]

                train_loader = DataLoader(
                    TensorDataset(x_train, y_train, z_train, label_train),
                    batch_size=self.batch_size,
                    shuffle=True,
                )
                val_loader = DataLoader(
                    TensorDataset(x_val, y_val, z_val, label_val),
                    batch_size=self.batch_size,
                    shuffle=False,
                )

                if self.multi_label:
                    fold_counts = label_train.sum(dim=0).cpu().numpy()
                    criterion = nn.BCEWithLogitsLoss()
                else:
                    fold_class_weights, fold_counts = self.compute_class_weights(label_train.cpu().numpy())
                    criterion = nn.CrossEntropyLoss(
                        weight=fold_class_weights.to(device),
                        label_smoothing=0.15
                    )

                # Re-initialize the entire model for each new fold to prevent data leakage across folds
                model = HVDNet(num_classes=self.num_classes, d=self.d).to(device)
                if getattr(self, 'pretrained_state_dict', None) is not None:
                    model.load_state_dict(self.pretrained_state_dict)
                
                # If fine-tuning, freeze everything except the classifier
                if getattr(self, 'fine_tune', False):
                    self.log_update.emit("[INFO] Fine-tuning mode active: Freezing feature extractors.")
                    for param in model.parameters():
                        param.requires_grad = False 
                    for param in model.classifier.parameters():
                        param.requires_grad = True
                    
                    # Use a much lower learning rate for fine-tuning
                    active_lr = 1e-4 
                    active_params = filter(lambda p: p.requires_grad, model.parameters())
                    optimizer = torch.optim.AdamW(active_params, lr=active_lr, weight_decay=self.weight_decay)
                else:
                    active_lr = self.learning_rate
                    optimizer = torch.optim.AdamW(
                        model.parameters(),
                        lr=active_lr,
                        weight_decay=self.weight_decay
                    )

                # Initialize scheduler
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, mode='min', factor=0.5, patience=4, min_lr=1e-6
                )
                self.best_val_loss_fold = float('inf')
                self.early_stop_counter = 0

                self.log_update.emit(
                    f"Fold {fold_idx}/{self.n_splits} | train={len(fold_train_idx)} val={len(fold_val_idx)} "
                    f"| train class counts={fold_counts.tolist()}"
                )

                for epoch in range(self.num_epochs):
                    self.wait_if_paused()
                    epoch_start = time.perf_counter()
                    
                    # 1. Set the default mode
                    model.train()
                    
                    # 2. If fine-tuning, override the frozen layers to eval mode
                    if getattr(self, 'fine_tune', False):
                        model.eval()               # Puts EVERYTHING (including BN/Dropout) in eval mode
                        model.classifier.train()   # Turns ONLY the classifier back to train mode

                    running_loss = 0.0
                    correct_predictions = 0
                    total_samples = 0

                    for batch_x, batch_y, batch_z, labels in train_loader:
                        self.wait_if_paused()
                        batch_x = move_tensor_to_device(batch_x, device)
                        batch_y = move_tensor_to_device(batch_y, device)
                        batch_z = move_tensor_to_device(batch_z, device)
                        labels = move_tensor_to_device(labels, device)
                        if self.use_augmentation and model.training:
                            # 1. Amplitude Scale
                            scale = torch.empty(batch_x.size(0), 1, 1).uniform_(0.8, 1.2).to(device)
                            batch_x = batch_x * scale
                            batch_y = batch_y * scale
                            batch_z = batch_z * scale
                            
                            # 2. Additive Noise
                            noise_std = 0.05
                            batch_x = batch_x + torch.randn_like(batch_x) * noise_std
                            batch_y = batch_y + torch.randn_like(batch_y) * noise_std
                            batch_z = batch_z + torch.randn_like(batch_z) * noise_std
                            
                            # 3. Random Temporal Shift (Roll) up to +/- 5% of the signal length (40 samples)
                            shift_amounts = torch.randint(-40, 40, (batch_x.size(0),)).to(device)
                            for i in range(batch_x.size(0)):
                                shift = shift_amounts[i].item()
                                batch_x[i] = torch.roll(batch_x[i], shifts=shift, dims=-1)
                                batch_y[i] = torch.roll(batch_y[i], shifts=shift, dims=-1)
                                batch_z[i] = torch.roll(batch_z[i], shifts=shift, dims=-1)
                            
                        if self.multi_label:
                            labels = labels.float()

                        optimizer.zero_grad()
                        logits, _ = model(batch_x, batch_y, batch_z)
                        loss = criterion(logits, labels)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()

                        running_loss += loss.item() * labels.size(0)
                        if self.multi_label:
                            predicted = (logits > 0.0).float()
                            total_samples += labels.numel()
                            correct_predictions += (predicted == labels).float().sum().item()
                        else:
                            predicted = torch.argmax(logits, dim=1)
                            total_samples += labels.size(0)
                            correct_predictions += (predicted == labels).sum().item()

                    train_loss = running_loss / max(total_samples, 1)
                    train_acc = 100.0 * correct_predictions / max(total_samples, 1)
                    if self.cv_mode == "Train on All (No CV)":
                        val_loss, val_acc = train_loss, train_acc
                    else:
                        val_loss, val_acc = self.evaluate_loader(model, criterion, val_loader, device)
                    scheduler.step(val_loss)
                    epoch_seconds = time.perf_counter() - epoch_start

                    completed_epoch_steps += 1
                    epoch_durations.append(epoch_seconds)
                    avg_epoch_seconds = float(np.mean(epoch_durations))
                    eta_seconds = avg_epoch_seconds * max(total_epoch_steps - completed_epoch_steps, 0)

                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_fold = fold_idx
                        best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

                    min_delta = 1e-4 if self.cv_mode == "Train on All (No CV)" else 0.0
                    if val_loss < self.best_val_loss_fold - min_delta:
                        self.best_val_loss_fold = val_loss
                        self.early_stop_counter = 0
                    else:
                        self.early_stop_counter += 1
                        if self.early_stop_counter >= self.patience:
                            self.log_update.emit(f"  Early stop at epoch {epoch + 1}")
                            break

                    self.epoch_update.emit(
                        fold_idx,
                        epoch + 1,
                        train_loss,
                        train_acc,
                        val_loss,
                        val_acc,
                        epoch_seconds,
                        eta_seconds,
                    )

            if best_state_dict is None:
                raise RuntimeError("Cross-validation did not produce a valid best model.")

            model.load_state_dict(best_state_dict)
            if self.multi_label:
                test_criterion = nn.BCEWithLogitsLoss()
            else:
                test_criterion = nn.CrossEntropyLoss()
            if test_loader is not None:
                test_loss, test_acc = self.evaluate_loader(model, test_criterion, test_loader, device)
            else:
                test_loss, test_acc = best_val_loss, 0.0
            self.test_update.emit(test_loss, test_acc)

            self.finished_update.emit({
                'best_state_dict': best_state_dict,
                'best_fold': best_fold,
                'best_val_loss': best_val_loss,
                'test_loss': test_loss,
                'test_acc': test_acc,
                'train_size': int(len(train_idx)),
                'test_size': int(len(test_idx)),
                'num_classes': self.num_classes,
                'd': self.d,
                'test_tensors': {
                    'x': x_test.detach().cpu(),
                    'y': y_test.detach().cpu(),
                    'z': z_test.detach().cpu(),
                    'labels': label_test.detach().cpu(),
                },
                'test_class_names': self.class_names,
            })
        except Exception as exc:
            self.error_update.emit(str(exc))

