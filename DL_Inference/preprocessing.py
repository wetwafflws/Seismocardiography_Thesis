import numpy as np
from scipy import signal
from .constants import TARGET_FS


def zscore_normalize(values):
    values = np.asarray(values, dtype=float)
    m, s = np.mean(values), np.std(values)
    return np.zeros_like(values) if s < 1e-12 else (values - m) / s


def pad_or_truncate(values, target_len=800):
    v = np.asarray(values, dtype=float)
    if len(v) < target_len:
        return np.pad(v, (0, target_len - len(v)), mode='constant')
    return v[:target_len]


def butter_bandpass(signals_dict, fs, lowcut=1.0, highcut=30.0, order=6):
    b, a = signal.butter(order, [lowcut, highcut], btype='bandpass', fs=fs)
    return {k: signal.filtfilt(b, a, np.asarray(v, dtype=float)) for k, v in signals_dict.items()}


def build_3beat_segments(r_peaks, signal_length):
    segs = []
    for i in range(len(r_peaks) - 3):
        s, e = int(r_peaks[i]), int(r_peaks[i + 3])
        if 0 <= s < e <= signal_length:
            segs.append({'segment_id': i, 'start_idx': s, 'end_idx': e})
    return segs
