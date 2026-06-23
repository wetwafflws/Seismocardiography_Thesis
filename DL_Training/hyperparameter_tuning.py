"""
Hyperparameter tuning worker for HVDNet.

Performs grid search over a configurable hyperparameter space.  Each trial
trains HVDNet from scratch (or optionally warm-starts from a pre-trained
state dict) on the **fixed** 80:10:10 train/val split.  Results are
reported via Qt signals and the top-N configurations are returned.
"""

import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from PyQt5.QtCore import QThread, pyqtSignal

from .model import HVDNet
from .utils import get_best_torch_device, move_tensor_to_device


def build_param_grid(param_ranges):
    """Return the Cartesian product of all parameter values.

    Parameters
    ----------
    param_ranges : dict of str → list
        e.g. ``{"d": [32, 64], "batch_size": [32, 64]}``

    Returns
    -------
    list of dict
        Each dict is one configuration with keys matching ``param_ranges``.
    """
    keys = list(param_ranges.keys())
    values = list(param_ranges.values())
    grid = []

    def _recurse(idx, current):
        if idx == len(keys):
            grid.append(dict(current))
            return
        for v in values[idx]:
            current[keys[idx]] = v
            _recurse(idx + 1, current)

    _recurse(0, {})
    return grid


class HyperparameterTuningWorker(QThread):
    """Grid-search hyperparameter tuning on a fixed train/val split."""

    log_update = pyqtSignal(str)
    trial_update = pyqtSignal(int, int, object, float, float, float)
    finished_update = pyqtSignal(object)   # top-5 configs list
    error_update = pyqtSignal(str)

    def __init__(self, x_tensor, y_tensor, z_tensor, label_tensor,
                 train_indices, val_indices, test_indices,
                 param_grid, num_classes=5, multi_label=False,
                 class_names=None, num_epochs=30, use_augmentation=True,
                 oversample_minority=False, pretrained_state_dict=None,
                 random_state=42, parent=None):
        super().__init__(parent)
        self.x_tensor = x_tensor
        self.y_tensor = y_tensor
        self.z_tensor = z_tensor
        self.label_tensor = label_tensor
        self.train_indices = train_indices
        self.val_indices = val_indices
        self.test_indices = test_indices
        self.param_grid = param_grid
        self.num_classes = num_classes
        self.multi_label = multi_label
        self.class_names = class_names or [str(i) for i in range(num_classes)]
        self.num_epochs = num_epochs
        self.use_augmentation = use_augmentation
        self.oversample_minority = oversample_minority
        self.pretrained_state_dict = pretrained_state_dict
        self.random_state = random_state
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def _compute_class_weights(self, labels_np):
        class_counts = np.bincount(labels_np, minlength=self.num_classes)
        total = class_counts.sum()
        weights = np.zeros(self.num_classes, dtype=np.float32)
        for i, count in enumerate(class_counts):
            if count > 0:
                weights[i] = total / (self.num_classes * count)
            else:
                weights[i] = 0.0
        return torch.tensor(weights, dtype=torch.float32), class_counts

    def _evaluate(self, model, criterion, loader, device):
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

        avg_loss = running_loss / max(total, 1)
        avg_acc = 100.0 * correct / max(total, 1)
        return avg_loss, avg_acc

    def run(self):
        try:
            device = get_best_torch_device()
            total_trials = len(self.param_grid)
            self.log_update.emit(
                f"[HP] Starting grid search: {total_trials} config(s) × "
                f"{self.num_epochs} epochs each on device {device}"
            )

            # Prepare data loaders for training and validation
            x_train_full = self.x_tensor[self.train_indices]
            y_train_full = self.y_tensor[self.train_indices]
            z_train_full = self.z_tensor[self.train_indices]
            label_train_full = self.label_tensor[self.train_indices]

            x_val = self.x_tensor[self.val_indices]
            y_val = self.y_tensor[self.val_indices]
            z_val = self.z_tensor[self.val_indices]
            label_val = self.label_tensor[self.val_indices]

            # Determine the effective d from pre-trained weights if warm-starting
            fixed_d = None
            if isinstance(self.pretrained_state_dict, dict) and len(self.pretrained_state_dict) > 0:
                # Infer d from the first conv layer weight shape: conv1.weight → (d, 1, k)
                for key in ('scnn_x.blocks.0.conv1.weight',):
                    if key in self.pretrained_state_dict:
                        fixed_d = self.pretrained_state_dict[key].shape[0]
                        self.log_update.emit(
                            f"[HP] Warm-start active — fixing d={fixed_d} from loaded model"
                        )
                        break

            results = []  # list of (config, val_loss, val_acc, elapsed)

            for trial_idx, config in enumerate(self.param_grid, start=1):
                if self._cancel:
                    self.log_update.emit("[HP] Tuning cancelled by user.")
                    break

                trial_start = time.perf_counter()

                # Unpack config
                d_val = config.get('d', 32)
                if fixed_d is not None:
                    d_val = fixed_d
                batch_size = config.get('batch_size', 64)
                lr = config.get('learning_rate', 3e-4)
                wd = config.get('weight_decay', 0.01)

                config_desc = (
                    f"d={d_val}, bs={batch_size}, lr={lr:.1e}, wd={wd}"
                )
                self.log_update.emit(
                    f"[HP] Trial {trial_idx}/{total_trials}: {config_desc}"
                )

                # Build data loaders with this trial's batch size
                train_dataset = TensorDataset(
                    x_train_full, y_train_full, z_train_full, label_train_full
                )
                train_loader = DataLoader(
                    train_dataset, batch_size=batch_size, shuffle=True
                )
                val_loader = DataLoader(
                    TensorDataset(x_val, y_val, z_val, label_val),
                    batch_size=batch_size, shuffle=False,
                )

                # --- Oversample minority classes (if enabled) ---
                if self.oversample_minority and not self.multi_label:
                    train_labels_np = label_train_full.cpu().numpy()
                    train_counts = np.bincount(train_labels_np)
                    if len(train_counts) > 0:
                        max_count = train_counts.max()
                        if max_count > 0:
                            oversampled_x = [x_train_full]
                            oversampled_y = [y_train_full]
                            oversampled_z = [z_train_full]
                            oversampled_labels = [label_train_full]

                            for c in range(len(train_counts)):
                                count = train_counts[c]
                                if 0 < count < max_count:
                                    num_needed = max_count - count
                                    class_mask = (label_train_full == c)
                                    class_indices = class_mask.nonzero(as_tuple=True)[0]
                                    if len(class_indices) > 0:
                                        sampled = class_indices[
                                            torch.randint(0, len(class_indices), (num_needed,))
                                        ]
                                        oversampled_x.append(x_train_full[sampled])
                                        oversampled_y.append(y_train_full[sampled])
                                        oversampled_z.append(z_train_full[sampled])
                                        oversampled_labels.append(label_train_full[sampled])

                            x_train = torch.cat(oversampled_x, dim=0)
                            y_train = torch.cat(oversampled_y, dim=0)
                            z_train = torch.cat(oversampled_z, dim=0)
                            label_train = torch.cat(oversampled_labels, dim=0)

                            train_loader = DataLoader(
                                TensorDataset(x_train, y_train, z_train, label_train),
                                batch_size=batch_size, shuffle=True,
                            )
                            self.log_update.emit(
                                f"  Oversampled: {train_labels_np.sum()} → "
                                f"{len(label_train)} samples"
                            )

                # --- Create model ---
                model = HVDNet(num_classes=self.num_classes, d=d_val).to(device)

                # Warm-start: load compatible keys from pre-trained state dict
                if isinstance(self.pretrained_state_dict, dict) and len(self.pretrained_state_dict) > 0:
                    filtered = {
                        k: v for k, v in self.pretrained_state_dict.items()
                        if k in model.state_dict()
                        and model.state_dict()[k].shape == v.shape
                    }
                    if filtered:
                        model.load_state_dict(filtered, strict=False)
                        self.log_update.emit(
                            f"  Warm-started from pre-trained model "
                            f"({len(filtered)}/{len(model.state_dict())} keys loaded)"
                        )

                # --- Loss & optimizer ---
                if self.multi_label:
                    criterion = nn.BCEWithLogitsLoss()
                else:
                    class_weights, _ = self._compute_class_weights(
                        label_train.cpu().numpy()
                    )
                    criterion = nn.CrossEntropyLoss(
                        weight=class_weights.to(device),
                        label_smoothing=0.15,
                    )

                optimizer = torch.optim.AdamW(
                    model.parameters(), lr=lr, weight_decay=wd
                )
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, mode='min', factor=0.5, patience=4, min_lr=1e-6
                )

                # --- Training loop ---
                patience = 10
                best_val_loss = float('inf')
                early_stop_counter = 0
                epoch_elapsed = 0.0

                for epoch in range(self.num_epochs):
                    if self._cancel:
                        break

                    epoch_start = time.perf_counter()
                    model.train()
                    running_loss = 0.0
                    correct = 0
                    total = 0

                    for batch_x, batch_y, batch_z, labels in train_loader:
                        batch_x = move_tensor_to_device(batch_x, device)
                        batch_y = move_tensor_to_device(batch_y, device)
                        batch_z = move_tensor_to_device(batch_z, device)
                        labels = move_tensor_to_device(labels, device)

                        if self.use_augmentation:
                            # Amplitude scaling
                            scale = torch.empty(batch_x.size(0), 1, 1).uniform_(0.8, 1.2).to(device)
                            batch_x = batch_x * scale
                            batch_y = batch_y * scale
                            batch_z = batch_z * scale
                            # Additive noise
                            noise_std = 0.05
                            batch_x = batch_x + torch.randn_like(batch_x) * noise_std
                            batch_y = batch_y + torch.randn_like(batch_y) * noise_std
                            batch_z = batch_z + torch.randn_like(batch_z) * noise_std
                            # Random shift
                            shifts = torch.randint(-40, 40, (batch_x.size(0),)).to(device)
                            for i in range(batch_x.size(0)):
                                s = shifts[i].item()
                                batch_x[i] = torch.roll(batch_x[i], shifts=s, dims=-1)
                                batch_y[i] = torch.roll(batch_y[i], shifts=s, dims=-1)
                                batch_z[i] = torch.roll(batch_z[i], shifts=s, dims=-1)

                        if self.multi_label:
                            labels = labels.float()

                        optimizer.zero_grad()
                        logits, _ = model(batch_x, batch_y, batch_z)
                        loss = criterion(logits, labels)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()

                        running_loss += loss.item() * (labels.numel() if self.multi_label else labels.size(0))
                        if self.multi_label:
                            pred = (logits > 0.0).float()
                            total += labels.numel()
                            correct += (pred == labels).float().sum().item()
                        else:
                            pred = torch.argmax(logits, dim=1)
                            total += labels.size(0)
                            correct += (pred == labels).sum().item()

                    train_loss = running_loss / max(total, 1)
                    train_acc = 100.0 * correct / max(total, 1)
                    val_loss, val_acc = self._evaluate(model, criterion, val_loader, device)
                    scheduler.step(val_loss)
                    epoch_time = time.perf_counter() - epoch_start
                    epoch_elapsed += epoch_time

                    # ── Per-epoch log ──
                    best_mark = " ★BEST" if val_loss < best_val_loss else ""
                    self.log_update.emit(
                        f"  Trial {trial_idx}/{total_trials} "
                        f"| Epoch {epoch+1:2d}/{self.num_epochs} | "
                        f"T: loss={train_loss:.4f} acc={train_acc:.2f}% | "
                        f"V: loss={val_loss:.4f} acc={val_acc:.2f}% | "
                        f"{epoch_time:.1f}s{best_mark}"
                    )

                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        early_stop_counter = 0
                    else:
                        early_stop_counter += 1
                        if early_stop_counter >= patience:
                            self.log_update.emit(
                                f"  ⏹ Early stop at epoch {epoch+1} "
                                f"(no improvement for {patience} epochs)"
                            )
                            break

                trial_elapsed = time.perf_counter() - trial_start
                val_loss_final, val_acc_final = self._evaluate(
                    model, criterion, val_loader, device
                )

                self.log_update.emit(
                    f"  ✓ Trial {trial_idx}/{total_trials} done — "
                    f"best_val_loss={best_val_loss:.4f} "
                    f"({trial_elapsed:.1f}s)"
                )

                results.append((config, best_val_loss, val_acc_final, trial_elapsed))
                self.trial_update.emit(
                    trial_idx, total_trials, config,
                    val_loss_final, val_acc_final, trial_elapsed,
                )

            # --- Sort and return top-5 ---
            results.sort(key=lambda r: r[1])  # by val_loss ascending
            top5 = [
                {
                    'config': r[0],
                    'val_loss': float(r[1]),
                    'val_acc': float(r[2]),
                    'elapsed_sec': float(r[3]),
                }
                for r in results[:5]
            ]

            self.log_update.emit("")
            self.log_update.emit("[HP] ╔══════════════════════════════════════════╗")
            self.log_update.emit("[HP] ║       Top-5 Hyperparameter Configs      ║")
            self.log_update.emit("[HP] ╚══════════════════════════════════════════╝")
            for rank, entry in enumerate(top5, start=1):
                c = entry['config']
                self.log_update.emit(
                    f"[HP]  #{rank}: d={c.get('d','?')}, "
                    f"bs={c.get('batch_size','?')}, "
                    f"lr={c.get('learning_rate','?'):.1e}, "
                    f"wd={c.get('weight_decay','?')}  |  "
                    f"val_loss={entry['val_loss']:.4f}, "
                    f"val_acc={entry['val_acc']:.2f}%  "
                    f"({entry['elapsed_sec']:.1f}s)"
                )

            self.finished_update.emit(top5)

        except Exception as exc:
            self.error_update.emit(f"[HP ERROR] {str(exc)}")
