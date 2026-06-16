from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import signal

from .styling import META_SUFFIX, REQUIRED_COLS, OPTIONAL_PPG_COL


def _read_csv_from_source(uploaded_file, selected_path: str) -> pd.DataFrame:
    read_kwargs = {"comment": "#", "engine": "python"}
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file, **read_kwargs)
    return pd.read_csv(selected_path, **read_kwargs)


def _resolve_meta_path(csv_path: str) -> Path:
    csv_file = Path(csv_path)
    return csv_file.with_name(f"{csv_file.stem}{META_SUFFIX}")


def _read_metadata_for_csv(csv_path: str) -> tuple[Optional[dict], str]:
    if not csv_path:
        return None, ""
    meta_path = _resolve_meta_path(csv_path)
    if not meta_path.exists():
        return None, str(meta_path)
    with meta_path.open("r", encoding="utf-8") as handle:
        return json.load(handle), str(meta_path)


def _get_csv_duration(path: Path) -> float:
    try:
        ts = pd.read_csv(path, usecols=["timestamp_ms"], comment="#")["timestamp_ms"]
        if len(ts) >= 2:
            return float((ts.iloc[-1] - ts.iloc[0]) / 1000.0)
    except Exception:
        pass
    return 0.0


def _generate_metadata_html(meta: Optional[dict], duration_s: float) -> str:
    if not meta:
        return f"""
        <html>
        <body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background-color: #f8f9fa; padding: 15px; color: #718096;">
            <div style="font-size: 14px; font-weight: bold; color: #e53e3e; margin-bottom: 8px;">No Metadata File Found</div>
            <p>To view detailed metadata, please ensure a matching <code>_meta.json</code> file exists alongside your CSV.</p>
            <table style="width: 100%; border-collapse: collapse; margin-top: 15px; background: white; border: 1px solid #e2e8f0; border-radius: 6px;">
                <tr style="background-color: #f7fafc;">
                    <td style="padding: 10px; font-weight: bold; border-bottom: 1px solid #e2e8f0;">Session Metric</td>
                    <td style="padding: 10px; font-weight: bold; text-align: right; border-bottom: 1px solid #e2e8f0;">Value</td>
                </tr>
                <tr>
                    <td style="padding: 10px; border-bottom: 1px solid #edf2f7; color: #4a5568;">Recording Duration</td>
                    <td style="padding: 10px; text-align: right; font-family: monospace; border-bottom: 1px solid #edf2f7; font-weight: bold; color: #2d3748;">{duration_s:.3f} seconds</td>
                </tr>
            </table>
        </body>
        </html>
        """

    initials = meta.get("patient_initials", "N/A")
    age = meta.get("age", "N/A")
    sex = meta.get("sex", "N/A")
    weight = meta.get("weight_kg", None)
    height = meta.get("height_cm", None)
    bmi = meta.get("bmi", None)
    
    weight_str = f"{weight:.1f} kg" if isinstance(weight, (int, float)) else "N/A"
    height_str = f"{height:.1f} cm" if isinstance(height, (int, float)) else "N/A"
    bmi_str = f"{bmi:.1f}" if isinstance(bmi, (int, float)) else "N/A"

    session_start_raw = meta.get("session_start", "")
    session_start = session_start_raw.replace("T", " ") if session_start_raw else "N/A"
    if "." in session_start:
        session_start = session_start.split(".")[0]

    conditions = meta.get("cardiac_conditions", [])
    cond_badges = ""
    for cond in (conditions if isinstance(conditions, list) else [str(conditions)]):
        style = "background-color: #c6f6d5; color: #22543d;" if cond.lower() == "normal" else "background-color: #fed7d7; color: #9b2c2c;"
        cond_badges += f'<span style="border-radius: 4px; padding: 2px 6px; font-size: 11px; font-weight: bold; margin-right: 4px; {style}">{cond}</span>'

    notes = meta.get("notes", "")

    scg_hz = meta.get("sample_rate_scg_hz", "N/A")
    ppg_hz = meta.get("sample_rate_ppg_hz", "N/A")
    
    filter_badge = f'<span style="border-radius: 4px; padding: 2px 6px; font-size: 11px; font-weight: bold; background-color: #c6f6d5; color: #22543d;">Yes</span>' if meta.get("filter_enabled", False) else '<span style="border-radius: 4px; padding: 2px 6px; font-size: 11px; font-weight: bold; background-color: #edf2f7; color: #4a5568;">No</span>'
    notch_badge = f'<span style="border-radius: 4px; padding: 2px 6px; font-size: 11px; font-weight: bold; background-color: #c6f6d5; color: #22543d;">Yes</span>' if meta.get("notch_50hz_enabled", False) else '<span style="border-radius: 4px; padding: 2px 6px; font-size: 11px; font-weight: bold; background-color: #edf2f7; color: #4a5568;">No</span>'

    html = f"""
    <html>
    <body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background-color: #f8f9fa; color: #2d3748; padding: 10px; margin: 0;">
        <table style="width: 100%; border-collapse: separate; border-spacing: 12px;">
            <tr>
                <!-- Patient Card -->
                <td style="width: 33%; vertical-align: top; background-color: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05);">
                    <div style="font-size: 15px; font-weight: bold; color: #2b6cb0; border-bottom: 2px solid #3182ce; padding-bottom: 6px; margin-bottom: 10px;">Patient Demographics</div>
                    <table style="width: 100%; border-collapse: collapse;">
                        <tr>
                            <td style="padding: 6px 0; border-bottom: 1px solid #edf2f7; font-weight: 600; color: #4a5568;">Initials</td>
                            <td style="padding: 6px 0; border-bottom: 1px solid #edf2f7; text-align: right; font-weight: bold; color: #1a202c;">{initials}</td>
                        </tr>
                        <tr>
                            <td style="padding: 6px 0; border-bottom: 1px solid #edf2f7; font-weight: 600; color: #4a5568;">Age</td>
                            <td style="padding: 6px 0; border-bottom: 1px solid #edf2f7; text-align: right; color: #2d3748;">{age} years</td>
                        </tr>
                        <tr>
                            <td style="padding: 6px 0; border-bottom: 1px solid #edf2f7; font-weight: 600; color: #4a5568;">Sex</td>
                            <td style="padding: 6px 0; border-bottom: 1px solid #edf2f7; text-align: right; color: #2d3748;">{sex}</td>
                        </tr>
                        <tr>
                            <td style="padding: 6px 0; border-bottom: 1px solid #edf2f7; font-weight: 600; color: #4a5568;">Height</td>
                            <td style="padding: 6px 0; border-bottom: 1px solid #edf2f7; text-align: right; color: #2d3748;">{height_str}</td>
                        </tr>
                        <tr>
                            <td style="padding: 6px 0; border-bottom: 1px solid #edf2f7; font-weight: 600; color: #4a5568;">Weight</td>
                            <td style="padding: 6px 0; border-bottom: 1px solid #edf2f7; text-align: right; color: #2d3748;">{weight_str}</td>
                        </tr>
                        <tr>
                            <td style="padding: 6px 0; font-weight: 600; color: #4a5568;">BMI</td>
                            <td style="padding: 6px 0; text-align: right; font-weight: bold; color: #2b6cb0;">{bmi_str}</td>
                        </tr>
                    </table>
                </td>

                <!-- Session / Recording Card -->
                <td style="width: 34%; vertical-align: top; background-color: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05);">
                    <div style="font-size: 15px; font-weight: bold; color: #2b6cb0; border-bottom: 2px solid #3182ce; padding-bottom: 6px; margin-bottom: 10px;">Session Information</div>
                    <table style="width: 100%; border-collapse: collapse;">
                        <tr>
                            <td style="padding: 6px 0; border-bottom: 1px solid #edf2f7; font-weight: 600; color: #4a5568;">Start Time</td>
                            <td style="padding: 6px 0; border-bottom: 1px solid #edf2f7; text-align: right; font-size: 12px; color: #2d3748;">{session_start}</td>
                        </tr>
                        <tr>
                            <td style="padding: 6px 0; border-bottom: 1px solid #edf2f7; font-weight: 600; color: #4a5568;">Duration</td>
                            <td style="padding: 6px 0; border-bottom: 1px solid #edf2f7; text-align: right; font-weight: bold; color: #dd6b20;">{duration_s:.3f} s</td>
                        </tr>
                        <tr>
                            <td style="padding: 6px 0; border-bottom: 1px solid #edf2f7; font-weight: 600; color: #4a5568;">Cardiac Status</td>
                            <td style="padding: 6px 0; border-bottom: 1px solid #edf2f7; text-align: right;">{cond_badges}</td>
                        </tr>
                    </table>
                    {f'<div style="margin-top: 10px; padding: 8px 12px; background-color: #ebf8ff; border-left: 4px solid #3182ce; border-radius: 4px; font-size: 12px; color: #2b6cb0; line-height: 1.4;"><strong>Notes:</strong> {notes}</div>' if notes else ''}
                </td>

                <!-- Hardware & Filtering Card -->
                <td style="width: 33%; vertical-align: top; background-color: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05);">
                    <div style="font-size: 15px; font-weight: bold; color: #2b6cb0; border-bottom: 2px solid #3182ce; padding-bottom: 6px; margin-bottom: 10px;">Device & Filtering</div>
                    <table style="width: 100%; border-collapse: collapse;">
                        <tr>
                            <td style="padding: 6px 0; border-bottom: 1px solid #edf2f7; font-weight: 600; color: #4a5568;">SCG rate</td>
                            <td style="padding: 6px 0; border-bottom: 1px solid #edf2f7; text-align: right; color: #2d3748; font-weight: bold;">{scg_hz} Hz</td>
                        </tr>
                        <tr>
                            <td style="padding: 6px 0; border-bottom: 1px solid #edf2f7; font-weight: 600; color: #4a5568;">PPG rate</td>
                            <td style="padding: 6px 0; border-bottom: 1px solid #edf2f7; text-align: right; color: #2d3748; font-weight: bold;">{ppg_hz} Hz</td>
                        </tr>
                        <tr>
                            <td style="padding: 6px 0; border-bottom: 1px solid #edf2f7; font-weight: 600; color: #4a5568;">Bandpass Filter</td>
                            <td style="padding: 6px 0; border-bottom: 1px solid #edf2f7; text-align: right;">{filter_badge}</td>
                        </tr>
                        <tr>
                            <td style="padding: 6px 0; font-weight: 600; color: #4a5568;">50Hz Notch Filter</td>
                            <td style="padding: 6px 0; text-align: right;">{notch_badge}</td>
                        </tr>
                    </table>
                </td>
            </tr>
        </table>
    </body>
    </html>
    """
    return html


def _prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = df.copy()
    out["timestamp_ms"] = pd.to_numeric(out["timestamp_ms"], errors="coerce")
    out["x_g"] = pd.to_numeric(out["x_g"], errors="coerce")
    out["y_g"] = pd.to_numeric(out["y_g"], errors="coerce")
    out["z_g"] = pd.to_numeric(out["z_g"], errors="coerce")
    out["beat_event"] = pd.to_numeric(out["beat_event"], errors="coerce").fillna(0).astype(int)
    if OPTIONAL_PPG_COL in out.columns:
        out[OPTIONAL_PPG_COL] = pd.to_numeric(out[OPTIONAL_PPG_COL], errors="coerce")

    out = out.dropna(subset=["timestamp_ms"]).sort_values("timestamp_ms").reset_index(drop=True)
    return out


def _compute_rate(scg_df: pd.DataFrame) -> tuple[float, float]:
    if len(scg_df) < 2:
        return 0.0, 0.0
    duration_s = (scg_df["timestamp_ms"].iloc[-1] - scg_df["timestamp_ms"].iloc[0]) / 1000.0
    if duration_s <= 0:
        return 0.0, 0.0
    actual_hz = (len(scg_df) - 1) / duration_s
    return duration_s, actual_hz


def _compute_rate_from_ts(ts_ms: np.ndarray) -> tuple[float, float]:
    if len(ts_ms) < 2:
        return 0.0, 0.0
    duration_s = (float(ts_ms[-1]) - float(ts_ms[0])) / 1000.0
    if duration_s <= 0:
        return 0.0, 0.0
    actual_hz = (len(ts_ms) - 1) / duration_s
    return duration_s, actual_hz


def _bandpass_ppg(ppg_signal: np.ndarray, fs: float, low_hz: float, high_hz: float) -> np.ndarray:
    if fs <= 0:
        return ppg_signal
    nyq = 0.5 * fs
    low = max(0.01, low_hz) / nyq
    high = min(0.99 * nyq, high_hz) / nyq
    if low >= high:
        return ppg_signal
    sos = signal.butter(2, [low, high], btype="bandpass", output="sos")
    return signal.sosfiltfilt(sos, ppg_signal)


def _detect_ppg_peaks(ppg_signal: np.ndarray, fs: float, max_bpm: float, prominence_factor: float) -> np.ndarray:
    if len(ppg_signal) < 3 or fs <= 0:
        return np.array([], dtype=int)
    min_distance = int(max(1, (60.0 / max(max_bpm, 1.0)) * fs))
    sig_range = np.percentile(ppg_signal, 95) - np.percentile(ppg_signal, 5)
    dynamic_prom = sig_range * prominence_factor if sig_range > 0 else prominence_factor
    peaks, _ = signal.find_peaks(ppg_signal, distance=min_distance, prominence=dynamic_prom)
    return peaks.astype(int)


def _swt_decompose(signal_in: np.ndarray, wavelet_name: str, level: int):
    """
    Stationary Wavelet Transform (à trous algorithm) implemented manually.

    Uses the filter banks from `pywt.Wavelet` but performs the recursive
    convolution-without-downsampling manually so that *level* is only limited
    by the signal length, not by pywt's internal SWT max-level constraint.

    Parameters
    ----------
    signal_in : ndarray (N,)
        Input signal.
    wavelet_name : str
        Name of the wavelet (e.g. ``"bior1.5"``).
    level : int
        Number of decomposition levels.

    Returns
    -------
    coeffs : list of tuples
        ``[(a1, d1), (a2, d2), ..., (a_level, d_level)]`` where each array
        has the same length as the input signal.
    """
    import pywt
    from scipy.ndimage import convolve1d

    w = pywt.Wavelet(wavelet_name)
    lo_d = np.asarray(w.dec_lo, dtype=float)
    hi_d = np.asarray(w.dec_hi, dtype=float)

    a = np.asarray(signal_in, dtype=float).copy()
    coeffs = []

    for j in range(1, level + 1):
        # Upsample filters: insert 2^(j-1)-1 zeros between coefficients
        up_factor = 2 ** (j - 1)
        if up_factor > 1:
            lo = np.zeros(len(lo_d) + (len(lo_d) - 1) * (up_factor - 1))
            hi = np.zeros(len(hi_d) + (len(hi_d) - 1) * (up_factor - 1))
            lo[::up_factor] = lo_d
            hi[::up_factor] = hi_d
        else:
            lo = lo_d.copy()
            hi = hi_d.copy()

        # Convolve (mode="constant" pads with zeros, like symmetric padding
        # commonly used in SWT implementations)
        a_next = convolve1d(a, lo, mode="constant", cval=0.0)
        d_j = convolve1d(a, hi, mode="constant", cval=0.0)

        coeffs.append((a_next, d_j))
        a = a_next  # next level uses approximation

    return coeffs


def _detect_ppg_peaks_swt_msp(
    ppg_signal: np.ndarray,
    fs: float,
    max_bpm: float = 200.0,
    swt_level: int = 7,
) -> np.ndarray:
    """
    PPG systolic peak detection using the SWT-MSP-GDF pipeline.

    Pipeline steps
    --------------
    1. **SWT Decomposition** – 7-level stationary wavelet transform (bior1.5).
    2. **Multiscale Sum & Product (MSP)** – discard high-freq (d₁,d₂) and
       baseline (d₇,a₇) subbands; form s₁ = d₃+d₄, s₂ = d₅+d₆+d₇,
       and the cross-scale product p = s₁ × s₂.
    3. **Adaptive Thresholding & Shannon Entropy Envelope** – zero-out
       coefficients below η = 0.01+σ(p); compute Shannon entropy
       s[n] = –p̃[n]·log(p̃[n]); smooth with zero-phase moving average
       of length L = ⌊0.2·Fₛ⌋.
    4. **Gaussian Derivative Filter (GDF) & Zero-Crossing Detection** –
       convolve envelope with first-order GDF kernel; locate negative-going
       zero-crossings → candidate peak indices; correct each candidate to
       the local maximum within a ±⌊0.02·Fₛ⌋ window.
    5. **Local Minimum Onset Detection** – for each adjacent peak pair,
       locate the global minimum in the original bandpass-filtered signal
       between them (returned as `onsets` alongside the corrected peaks).

    Parameters
    ----------
    ppg_signal : ndarray
        Bandpass-filtered PPG signal.
    fs : float
        Sampling rate in Hz.
    max_bpm : float
        Maximum expected heart rate in BPM (used for minimum-distance
        rejection of spurious zero-crossings).
    swt_level : int
        Number of SWT decomposition levels.

    Returns
    -------
    peaks : ndarray
        Indices of detected systolic peaks.
    """
    from scipy.ndimage import uniform_filter1d

    n = len(ppg_signal)
    # Need enough samples for the upsampled filters at the deepest level
    min_samples = 2 ** (swt_level - 1) * 10 + 1  # conservative bound
    if n < min_samples or fs <= 0:
        return np.array([], dtype=int)

    # ── 1. SWT Decomposition (manual à trous) ────────────────────────────
    coeffs = _swt_decompose(ppg_signal, wavelet_name="bior1.5", level=swt_level)
    # coeffs[j-1] = (approx_j, detail_j)

    # Extract detail subbands (1-indexed for clarity)
    d = [None]  # dummy index-0 so d[j] corresponds to level j
    a_prev = ppg_signal  # a₀ = original signal
    for j in range(1, swt_level + 1):
        a_j, d_j = coeffs[j - 1]
        d.append(d_j)
        a_prev = a_j

    # ── 2. Multiscale Sum & Product ───────────────────────────────────────
    # s₁ = d₃ + d₄   (≈ 4–15 Hz at Fs = 125 Hz)
    # s₂ = d₅ + d₆ + d₇  (≈ 0.5–4 Hz)
    s1 = d[3] + d[4]
    s2 = d[5] + d[6] + d[7]
    p = s1 * s2  # cross-scale product

    # ── 3. Adaptive Thresholding & Shannon Entropy Envelope ──────────────
    sigma_p = np.std(p)
    eta = 0.01 + sigma_p
    p_tilde = np.where(np.abs(p) >= eta, np.abs(p), 0.0)

    # Normalise to [0, 1] so that Shannon entropy is well-defined and
    # non-negative (the formula s = –x·log(x) assumes x ∈ [0, 1]).
    p_max = float(np.max(p_tilde))
    if p_max > 0.0:
        p_norm = p_tilde / p_max
    else:
        p_norm = p_tilde.copy()

    # Shannon entropy  s[n] = –p̃[n] · log(p̃[n])    with p̃ ∈ [0,1]
    with np.errstate(divide="ignore", invalid="ignore"):
        s_entropy = -p_norm * np.log(p_norm)
        s_entropy = np.nan_to_num(s_entropy, nan=0.0, posinf=0.0, neginf=0.0)

    # Zero-phase moving average smoothing
    L = max(1, int(np.floor(0.2 * fs)))
    if L > 1:
        envelope = uniform_filter1d(s_entropy, size=L, mode="constant")
    else:
        envelope = s_entropy.copy()

    # ── 4. GDF Kernel & Zero-Crossing Peak Detection ─────────────────────
    M = int(np.floor(2.0 * fs))
    sigma1 = max(1, int(np.floor(0.05 * fs)))

    m_idx = np.arange(1, M + 1, dtype=float)
    g = np.exp(-((m_idx - M / 2.0) ** 2) / (2.0 * sigma1 ** 2))
    hd = np.diff(g)  # first-order difference → GDF kernel (length M-1)

    z = np.convolve(envelope, hd, mode="same")

    # Detect both polarities of zero-crossings
    # z[n] positive → signal increasing;  z[n] negative → signal decreasing
    # negative-going (pos→neg) marks a peak; positive-going (neg→pos) marks a trough
    neg_going = np.where((z[:-1] > 0) & (z[1:] <= 0))[0] + 1
    pos_going = np.where((z[:-1] < 0) & (z[1:] >= 0))[0] + 1

    # Auto-select polarity: choose the set whose candidates predominantly sit
    # near signal maxima (systolic peaks) in a wider local window.
    r_check = max(1, int(np.floor(0.05 * fs)))  # ≈ 50 ms
    _frac_near_sig_max = lambda cand: np.mean([
        ppg_signal[i] >= np.percentile(ppg_signal[max(0, i - r_check): min(n, i + r_check + 1)], 90)
        for i in cand
    ]) if len(cand) > 0 else 0.0

    frac_neg = _frac_near_sig_max(neg_going) if len(neg_going) > 0 else 0.0
    frac_pos = _frac_near_sig_max(pos_going) if len(pos_going) > 0 else 0.0

    if frac_neg >= frac_pos:
        zc_candidates = neg_going
    else:
        zc_candidates = pos_going

    if len(zc_candidates) == 0:
        return np.array([], dtype=int)

    # Correct each candidate to the local maximum in the *original bandpass-
    # filtered signal* (not the envelope).  The envelope peak from the SWT-MSP
    # pipeline sits on the falling edge after systole, so we search a wider
    # window (~150 ms) in the PPG signal itself.
    r_sig = max(2, int(np.floor(0.15 * fs)))  # ≈ 150 ms
    corrected = []
    for idx in zc_candidates:
        lo = max(0, idx - r_sig)
        hi = min(n, idx + 1)
        local_max = lo + int(np.argmax(ppg_signal[lo:hi]))
        corrected.append(local_max)
    corrected = np.array(corrected, dtype=int)

    # Discard candidates too close to signal boundaries (SWT edge artifacts)
    edge_margin = int(0.5 * fs)  # half-second margin
    corrected = corrected[corrected >= edge_margin]

    # Remove duplicates and enforce minimum-distance constraint
    min_dist = int(max(1, (60.0 / max(max_bpm, 1.0)) * fs))
    if len(corrected) > 0:
        corrected = np.unique(corrected)
        peaks = [corrected[0]]
        for cp in corrected[1:]:
            if cp - peaks[-1] >= min_dist:
                peaks.append(cp)
        peaks = np.array(peaks, dtype=int)
    else:
        peaks = np.array([], dtype=int)

    return peaks.astype(int)


def format_timestamp(seconds_val: float) -> str:
    hours = int(seconds_val // 3600)
    minutes = int((seconds_val % 3600) // 60)
    seconds = seconds_val % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:07.4f}"


def parse_timestamp_to_seconds(time_str: str) -> float:
    parts = str(time_str).strip().split(":")
    if len(parts) != 3:
        return 0.0
    h, m, s = parts
    return int(h) * 3600 + int(m) * 60 + float(s)


def _build_peaks_payload(peak_seconds, record_name: str, peak_label: str) -> dict:
    timestamps = [format_timestamp(float(sec)) for sec in peak_seconds]
    return {f"{record_name}_{peak_label}_Peaks": timestamps}


def save_peaks_to_json(peaks_indices, fs, record_name, output_dir="Saved_Peaks", peak_label="AO") -> str:
    os.makedirs(output_dir, exist_ok=True)
    fs_safe = float(fs) if fs else 0.0
    peak_seconds = np.asarray(peaks_indices, dtype=float) / fs_safe if fs_safe > 0 else []
    data = _build_peaks_payload(peak_seconds, record_name, peak_label)
    out_path = os.path.join(output_dir, f"{record_name}_{peak_label}_Peaks.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)
    return out_path


def save_peaks_seconds_to_json(peak_seconds, record_name, output_dir="Saved_Peaks", peak_label="AO") -> str:
    os.makedirs(output_dir, exist_ok=True)
    data = _build_peaks_payload(peak_seconds, record_name, peak_label)
    out_path = os.path.join(output_dir, f"{record_name}_{peak_label}_Peaks.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)
    return out_path
