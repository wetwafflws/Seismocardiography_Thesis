import numpy as np
import torch
from PyQt5.QtCore import QThread, pyqtSignal

from .constants import TARGET_FS
from .preprocessing import zscore_normalize, pad_or_truncate, butter_bandpass, build_3beat_segments
from .utils import move_to_device


class InferenceWorker(QThread):
    finished = pyqtSignal(object)
    error_sig = pyqtSignal(str)
    progress = pyqtSignal(int)
    log_sig = pyqtSignal(str)

    def __init__(self, model, patient_data, device, parent=None):
        super().__init__(parent)
        self.model = model
        self.patient_data = patient_data
        self.device = device

    def run(self):
        try:
            fs = self.patient_data['fs']
            self.log_sig.emit("Filtering 1-30 Hz bandpass...")
            filtered = butter_bandpass(self.patient_data['signals'], fs)
            peaks = np.asarray(self.patient_data['r_peaks_indices'], dtype=int)
            self.log_sig.emit(f"Building segments from {len(peaks)} peaks...")
            segments = build_3beat_segments(peaks, self.patient_data['signal_length'])

            if not segments:
                self.error_sig.emit("No valid segments from peak annotations.")
                return

            self.log_sig.emit(f"Running inference on {len(segments)} segments...")
            all_logits, attns_x, attns_y, attns_z = [], [], [], []
            total = len(segments)

            self.model.eval()
            with torch.no_grad():
                for idx, seg in enumerate(segments):
                    s, e = seg['start_idx'], seg['end_idx']
                    sx = pad_or_truncate(zscore_normalize(filtered['AccX'][s:e]), 800)
                    sy = pad_or_truncate(zscore_normalize(filtered['AccY'][s:e]), 800)
                    sz = pad_or_truncate(zscore_normalize(filtered['AccZ'][s:e]), 800)

                    xt = move_to_device(torch.tensor(sx, dtype=torch.float32).unsqueeze(0).unsqueeze(0), self.device)
                    yt = move_to_device(torch.tensor(sy, dtype=torch.float32).unsqueeze(0).unsqueeze(0), self.device)
                    zt = move_to_device(torch.tensor(sz, dtype=torch.float32).unsqueeze(0).unsqueeze(0), self.device)

                    logits, (ax, ay, az) = self.model(xt, yt, zt)
                    all_logits.append(logits.cpu())
                    attns_x.append(ax.cpu())
                    attns_y.append(ay.cpu())
                    attns_z.append(az.cpu())

                    if (idx + 1) % 50 == 0 or idx == total - 1:
                        self.progress.emit(int((idx + 1) / total * 100))

            all_logits = torch.cat(all_logits, dim=0)
            probs = torch.softmax(all_logits, dim=1).numpy()
            mean_probs = probs.mean(axis=0)
            pred_classes = np.argmax(probs, axis=1)
            vote_counts = np.bincount(pred_classes, minlength=probs.shape[1])
            final_pred = int(np.argmax(vote_counts))

            self.log_sig.emit(f"Inference complete: {total} segments processed.")
            self.finished.emit({
                'num_segments': total, 'mean_probabilities': mean_probs,
                'prediction': final_pred, 'probabilities_all': probs,
                'predicted_classes': pred_classes, 'segments': segments,
                'filtered_signals': filtered, 'patient_data': self.patient_data,
                'attentions': (attns_x, attns_y, attns_z),
            })
        except Exception as e:
            self.error_sig.emit(str(e))
