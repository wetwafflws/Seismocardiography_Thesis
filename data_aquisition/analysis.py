from __future__ import annotations

import json
import time
import traceback

import numpy as np
import pandas as pd
from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtWidgets import QTableWidgetItem
from scipy import signal

from .styling import OPTIONAL_PPG_COL
from .data_loader import _bandpass_ppg, _detect_ppg_peaks, _detect_ppg_peaks_swt_msp, _compute_rate_from_ts, _prepare_df, format_timestamp, save_peaks_to_json, save_peaks_seconds_to_json, _build_peaks_payload
from .metrics import compute_ptt_metrics, match_intervals_by_time, compute_paper_metrics, _estimate_peak_lag_samples, _ptt_window_samples, _calculate_high_corr_ptt
from .processing import resample_for_processing, apply_mti_filter, apply_scg_bandpass, svmd, select_ao_modes, extract_ao_peaks, combined_sqa_for_signal, build_sample_bad_mask, sqa_rms
from .export import export_subject_for_ml


def compute_detection_metrics(detected_peaks, reference_peaks, fs_ao, fs_ref, tolerance_seconds=0.15, already_aligned=False):
    detected = np.asarray(detected_peaks, dtype=float)
    reference = np.asarray(reference_peaks, dtype=float)
    if len(reference) == 0:
        return None

    detected = np.sort(detected)
    reference = np.sort(reference)
    detected_s = detected / float(fs_ao)
    reference_s = reference / float(fs_ref)
    if already_aligned:
        lag_seconds = 0.0
    else:
        lag_seconds = _estimate_peak_lag_samples(detected, reference, fs_ao, fs_ref)
    window_min, window_max = _ptt_window_samples(lag_seconds, tolerance_seconds)

    used = np.zeros(len(detected_s), dtype=bool)
    matched_ref = np.zeros(len(reference_s), dtype=bool)
    tp = 0

    for ref_idx, ref in enumerate(reference_s):
        candidates = np.where((~used) & (detected_s - ref >= window_min) & (detected_s - ref <= window_max))[0]
        if len(candidates) == 0:
            continue
        closest_idx = candidates[np.argmin(np.abs(detected_s[candidates] - ref))]
        used[closest_idx] = True
        matched_ref[ref_idx] = True
        tp += 1

    fp = int(np.sum(~used))
    fn = int(np.sum(~matched_ref))
    fp_peaks = detected[~used]
    fn_peaks = reference[~matched_ref]

    se = tp / (tp + fn) * 100.0 if (tp + fn) > 0 else np.nan
    p = tp / (tp + fp) * 100.0 if (tp + fp) > 0 else np.nan
    acc = tp / (tp + fp + fn) * 100.0 if (tp + fp + fn) > 0 else np.nan
    der = (fp + fn) / (tp + fn) * 100.0 if (tp + fn) > 0 else np.nan

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "SE": se,
        "P": p,
        "ACC": acc,
        "DER": der,
        "fp_peaks": fp_peaks,
        "fn_peaks": fn_peaks,
        "fp_times_s": fp_peaks / float(fs_ao),
        "fn_times_s": fn_peaks / float(fs_ref),
    }


def _clear_layout(layout):
    while layout.count():
        item = layout.takeAt(0)
        widget = item.widget()
        child_layout = item.layout()
        if widget is not None:
            widget.deleteLater()
        elif child_layout is not None:
            _clear_layout(child_layout)


def _table_from_dataframe(table: QTableWidget, df: pd.DataFrame):
    table.clear()
    table.setRowCount(0)
    table.setColumnCount(0)
    if df is None or df.empty:
        return
    table.setRowCount(len(df))
    table.setColumnCount(len(df.columns))
    table.setHorizontalHeaderLabels([str(c) for c in df.columns])
    for row_index, row in enumerate(df.itertuples(index=False)):
        for col_index, value in enumerate(row):
            table.setItem(row_index, col_index, QTableWidgetItem(str(value)))
    table.resizeColumnsToContents()


class AnalysisWorker(QThread):
    progress = pyqtSignal(int)
    status = pyqtSignal(str)
    finished_result = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, mode: str, inputs: dict):
        super().__init__()
        self.mode = mode
        self.inputs = inputs

    def run(self):
        try:
            if self.mode == "window":
                result = run_window_analysis(self.inputs)
            else:
                result = run_full_record_analysis(self.inputs, progress_callback=self.progress.emit, status_callback=self.status.emit)
            self.finished_result.emit(result)
        except Exception:
            self.failed.emit(traceback.format_exc())


def _current_ppg_info(df: pd.DataFrame, beat_times_s: np.ndarray, beat_source: str, ppg_bp_low: float, ppg_bp_high: float, ppg_max_bpm: float, ppg_prom: float, fs_proc: float):
    if df.empty or OPTIONAL_PPG_COL not in df.columns:
        return {
            "ppg_vis_filtered": None,
            "ppg_vis_peaks_idx": np.array([], dtype=int),
            "ppg_vis_fs": 0.0,
            "ref_fs": 100.0,
            "ppg_peaks_ref": np.array([], dtype=int),
            "ppg_peaks_full": np.array([], dtype=int),
            "ppg_time_s": np.array([], dtype=float),
            "ppg_peak_times_s": np.array([], dtype=float),
            "beat_times_s": beat_times_s,
        }

    ppg_ts = df["timestamp_ms"].to_numpy(dtype=float)
    _, ppg_vis_fs = _compute_rate_from_ts(ppg_ts)
    ppg_signal = df[OPTIONAL_PPG_COL].to_numpy(dtype=float)
    ppg_vis_filtered = _bandpass_ppg(ppg_signal, ppg_vis_fs, float(ppg_bp_low), float(ppg_bp_high))

    # Select detection method based on beat_source
    ppg_as_beat_ref = beat_source in ("Detect from PPG raw", "Detect from PPG (SWT-MSP)")
    if beat_source == "Detect from PPG (SWT-MSP)":
        ppg_vis_peaks_idx = _detect_ppg_peaks_swt_msp(
            ppg_vis_filtered, ppg_vis_fs, max_bpm=float(ppg_max_bpm)
        )
    else:
        ppg_vis_peaks_idx = _detect_ppg_peaks(
            ppg_vis_filtered, ppg_vis_fs, float(ppg_max_bpm), float(ppg_prom)
        )

    ppg_time_s = (ppg_ts - float(ppg_ts[0])) / 1000.0 if len(ppg_ts) > 0 else np.array([], dtype=float)
    if ppg_as_beat_ref and len(ppg_vis_peaks_idx) > 0:
        beat_times_s = ppg_time_s[ppg_vis_peaks_idx]

    ref_fs = float(ppg_vis_fs) if ppg_as_beat_ref and ppg_vis_fs > 0 else 100.0
    ppg_peaks_ref = (beat_times_s * ref_fs).astype(int) if len(beat_times_s) > 0 else np.array([], dtype=int)
    ppg_peaks_full = (beat_times_s * float(fs_proc)).astype(int) if len(beat_times_s) > 0 else np.array([], dtype=int)
    ppg_peak_times_s = ppg_time_s[ppg_vis_peaks_idx] if len(ppg_vis_peaks_idx) > 0 else np.array([], dtype=float)

    return {
        "ppg_vis_filtered": ppg_vis_filtered,
        "ppg_vis_peaks_idx": ppg_vis_peaks_idx,
        "ppg_vis_fs": float(ppg_vis_fs),
        "ref_fs": float(ref_fs),
        "ppg_peaks_ref": ppg_peaks_ref,
        "ppg_peaks_full": ppg_peaks_full,
        "ppg_time_s": ppg_time_s,
        "ppg_peak_times_s": ppg_peak_times_s,
        "beat_times_s": beat_times_s,
    }


def _processing_signal(scg_raw: np.ndarray, fs_infer: float, target_fs: float, preprocessing_mode: str):
    scg_proc_full, fs_proc = resample_for_processing(scg_raw, fs_infer, target_fs=target_fs)
    if preprocessing_mode == "MTI + Detrend + Median":
        scg_proc_full = apply_mti_filter(scg_proc_full)
    elif preprocessing_mode == "Bandpass 1-40 Hz":
        scg_proc_full = apply_scg_bandpass(scg_proc_full, fs_proc, low_hz=1.0, high_hz=40.0)
    return scg_proc_full, fs_proc

def run_window_analysis(inputs: dict) -> dict:
    scg_proc_full = inputs["scg_proc_full"]
    fs_proc = float(inputs["fs_proc"])
    start_time = float(inputs["start_time"])
    window_size = float(inputs["window_size"])
    start_idx = int(start_time * fs_proc)
    end_idx = min(int((start_time + window_size) * fs_proc), len(scg_proc_full))
    scg_window = scg_proc_full[start_idx:end_idx]
    if len(scg_window) < 25:
        return {"warning": "Window too short for SVMD."}

    # Slice the raw signal window if raw signal is available
    if "scg_raw" in inputs and "fs_infer" in inputs and len(inputs["scg_raw"]) > 0:
        scg_raw = inputs["scg_raw"]
        fs_infer = float(inputs["fs_infer"])
        start_raw_idx = int(start_time * fs_infer)
        end_raw_idx = min(int((start_time + window_size) * fs_infer), len(scg_raw))
        scg_raw_window = scg_raw[start_raw_idx:end_raw_idx]
        if len(scg_raw_window) == len(scg_window):
            scg_raw_window_resampled = scg_raw_window
        else:
            scg_raw_window_resampled = signal.resample(scg_raw_window, len(scg_window)) if len(scg_raw_window) > 0 else np.array([])
    else:
        scg_raw_window_resampled = np.array([])

    modes, omegas = svmd(scg_window, max_alpha=int(inputs["svmd_alpha"]), tau=0, stopc=3)
    if len(omegas) == 0:
        return {"warning": "SVMD returned no modes. Try adjusting parameters."}

    s_ao, wfs, wf_mean, selected_idx = select_ao_modes(modes, omegas, fs_proc)
    s_ao_7, envelope, smoothed_env, peaks = extract_ao_peaks(s_ao, fs_proc, float(inputs["prominence_factor"]), power=int(inputs["power_exp"]))

    center_freq_hz = np.abs(omegas) * fs_proc

    ppg_peaks_full = inputs["ppg_peaks_full"]
    beat_times_s = inputs["beat_times_s"]
    ppg_peaks_ref = inputs["ppg_peaks_ref"]
    ppg_window_mask = (beat_times_s >= start_time) & (beat_times_s < start_time + window_size)
    ppg_peaks_window_ref = ppg_peaks_ref[ppg_window_mask] if len(ppg_peaks_ref) > 0 else np.array([], dtype=int)
    ppg_peaks_window = ppg_peaks_full[(ppg_peaks_full >= start_idx) & (ppg_peaks_full < end_idx)] - start_idx
    peaks_abs = peaks + start_idx

    # Find PTT based on the highly correlated segment if enabled
    shift_ppg_align = bool(inputs.get("shift_ppg_align", True))
    if shift_ppg_align:
        ptt_seconds, _seg = _calculate_high_corr_ptt(peaks_abs, ppg_peaks_window_ref, fs_proc, float(inputs["ref_fs"]), window_secs=min(15.0, window_size))
    else:
        ptt_seconds = 0.0
    
    # Store original unshifted peaks for physiological PTT computation
    original_ppg_window_ref = ppg_peaks_window_ref.copy()
    
    # Shift PPG peaks backward by PTT to align with SCG AO peaks
    ppg_peaks_window_ref = ppg_peaks_window_ref - int(ptt_seconds * float(inputs["ref_fs"]))
    ppg_peaks_window = ppg_peaks_window - int(ptt_seconds * fs_proc)
    
    # Filter out any peaks that become negative after shifting
    valid_ref_mask = ppg_peaks_window_ref >= 0
    ppg_peaks_window_ref = ppg_peaks_window_ref[valid_ref_mask]
    original_ppg_window_ref = original_ppg_window_ref[valid_ref_mask]
    
    valid_full_mask = ppg_peaks_window >= 0
    ppg_peaks_window = ppg_peaks_window[valid_full_mask]

    detection_metrics_window = None
    if len(peaks_abs) > 0 and len(ppg_peaks_window_ref) > 0:
        detection_metrics_window = compute_detection_metrics(peaks_abs, ppg_peaks_window_ref, fs_proc, float(inputs["ref_fs"]), tolerance_seconds=0.2, already_aligned=shift_ppg_align)

    comparison = None
    iqr_removed_ao_centers_s = np.array([])
    iqr_removed_ppg_centers_s = np.array([])
    if len(peaks) > 1 and len(ppg_peaks_window) > 1:
        (
            ao_intervals_ms,
            ppg_intervals_ms,
            ao_centers_s,
            ppg_centers_s,
            iqr_removed_ao_centers_s,
            iqr_removed_ppg_centers_s,
        ) = match_intervals_by_time(peaks, ppg_peaks_window, fs_proc, apply_iqr=bool(inputs["use_iqr_filter"]))
        if len(ao_intervals_ms) > 0:
            comparison = {
                "ao_intervals_ms": ao_intervals_ms,
                "ppg_intervals_ms": ppg_intervals_ms,
                "ao_centers_s": ao_centers_s,
                "ppg_centers_s": ppg_centers_s,
                "iqr_removed_ao_centers_s": iqr_removed_ao_centers_s,
                "iqr_removed_ppg_centers_s": iqr_removed_ppg_centers_s,
                "correlation": np.corrcoef(ao_intervals_ms, ppg_intervals_ms)[0, 1] if len(ao_intervals_ms) > 1 else np.nan,
                "rmse": np.sqrt(np.mean((ao_intervals_ms - ppg_intervals_ms) ** 2)),
                "mae": np.mean(np.abs(ao_intervals_ms - ppg_intervals_ms)),
                "mean_diff": np.mean(ao_intervals_ms - ppg_intervals_ms),
                "std_diff": np.std(ao_intervals_ms - ppg_intervals_ms),
                "mean_intervals": (ao_intervals_ms + ppg_intervals_ms) / 2,
                "diff_intervals": ao_intervals_ms - ppg_intervals_ms,
                "paper_metrics": compute_paper_metrics(ao_intervals_ms, ppg_intervals_ms),
                "ptt_metrics": compute_ptt_metrics(peaks_abs, original_ppg_window_ref, fs_proc, float(inputs["ref_fs"])),
            }

    return {
        "warning": None,
        "start_idx": start_idx,
        "end_idx": end_idx,
        "start_time": start_time,
        "window_size": window_size,
        "time_axis": np.linspace(start_time, start_time + window_size, len(scg_window)) if len(scg_window) > 0 else np.array([]),
        "scg_window": scg_window,
        "scg_raw_window_resampled": scg_raw_window_resampled,
        "modes": modes,
        "omegas": omegas,
        "selected_idx": selected_idx,
        "center_freq_hz": center_freq_hz,
        "s_ao": s_ao,
        "s_ao_7": s_ao_7,
        "envelope": envelope,
        "smoothed_env": smoothed_env,
        "peaks": peaks,
        "peaks_abs": peaks_abs,
        "ppg_peaks_window": ppg_peaks_window,
        "ppg_peaks_window_ref": ppg_peaks_window_ref,
        "detection_metrics": detection_metrics_window,
        "comparison": comparison,
        "iqr_removed_ao_centers_s": iqr_removed_ao_centers_s,
        "iqr_removed_ppg_centers_s": iqr_removed_ppg_centers_s,
    }


def run_full_record_analysis(inputs: dict, progress_callback=None, status_callback=None) -> dict:
    scg_proc_full = inputs["scg_proc_full"]
    scg_raw = inputs["scg_raw"]
    fs_proc = float(inputs["fs_proc"])
    fs_infer = float(inputs["fs_infer"])
    trim_start = float(inputs["trim_start"])
    trim_end = float(inputs["trim_end"])
    beat_times_s = inputs["beat_times_s"]
    ppg_peaks_ref = inputs["ppg_peaks_ref"]
    ppg_peaks_full = inputs["ppg_peaks_full"]
    ppg_peak_times_s = inputs["ppg_peak_times_s"]
    use_iqr_filter = bool(inputs["use_iqr_filter"])
    show_sqa_overlay = bool(inputs["show_sqa_overlay"])
    exclude_bad_windows = bool(inputs["exclude_bad_windows"])
    bad_window_fraction_threshold = float(inputs["bad_window_fraction_threshold"])

    start_idx_global = int(trim_start * fs_proc)
    end_idx_global = int(trim_end * fs_proc)
    scg_proc_trim = scg_proc_full[start_idx_global:end_idx_global]
    scg_raw_trim = scg_raw[int(trim_start * fs_infer):int(trim_end * fs_infer)]
    ppg_peaks_full_trim = ppg_peaks_full[(ppg_peaks_full >= start_idx_global) & (ppg_peaks_full < end_idx_global)] - start_idx_global
    ppg_ref_mask = (beat_times_s >= trim_start) & (beat_times_s < trim_end)
    ppg_peaks_ref_trim = ppg_peaks_ref[ppg_ref_mask] if len(ppg_peaks_ref) > 0 else np.array([], dtype=int)

    total_duration = len(scg_proc_trim) / fs_proc if fs_proc > 0 else 0.0
    window_duration = 10.0
    num_windows = int(np.ceil(total_duration / window_duration)) if total_duration > 0 else 0

    sqa_result_full_record = None
    sample_bad_mask_full_record = None
    if show_sqa_overlay:
        sqa_result_full_record = combined_sqa_for_signal(
            scg_proc_trim,
            fs=fs_proc,
            segment_seconds=float(inputs["sqa_segment_seconds"]),
            min_flags=int(inputs["min_flags_to_reject"]),
            kurt_thresh=float(inputs["kurt_thresh"]),
            zcr_low=float(inputs["zcr_low"]),
            zcr_high=float(inputs["zcr_high"]),
            env_thresh=float(inputs["env_thresh"]),
            rms_low_percentile=int(inputs["rms_low_percentile"]),
            rms_high_percentile=int(inputs["rms_high_percentile"]),
            rms_low_mad_mult=float(inputs["rms_low_mad_mult"]),
            rms_high_mad_mult=float(inputs["rms_high_mad_mult"]),
        )
        sample_bad_mask_full_record = build_sample_bad_mask(len(scg_proc_trim), sqa_result_full_record)

    all_ao_peaks = []
    all_ao_intervals = []
    all_ao_intervals_times = []
    skipped_bad_windows = 0
    started = time.time()

    for i in range(num_windows):
        window_start = i * window_duration
        window_end = min(window_start + window_duration, total_duration)
        if status_callback:
            status_callback(f"Processing window {i + 1}/{num_windows} ({window_start:.1f}s - {window_end:.1f}s)")
        if progress_callback and num_windows > 0:
            progress_callback(int((i + 1) / num_windows * 100))

        start_idx_w = int(window_start * fs_proc)
        end_idx_w = int(window_end * fs_proc)
        if end_idx_w <= start_idx_w:
            continue

        if sample_bad_mask_full_record is not None and exclude_bad_windows:
            bad_frac_window = float(np.mean(sample_bad_mask_full_record[start_idx_w:end_idx_w]))
            if bad_frac_window >= bad_window_fraction_threshold:
                skipped_bad_windows += 1
                continue

        scg_window = scg_proc_trim[start_idx_w:end_idx_w]
        modes_w, omegas_w = svmd(scg_window, max_alpha=int(inputs["svmd_alpha"]), tau=0, stopc=3)
        if len(omegas_w) == 0:
            continue

        s_ao_w, _, _, _ = select_ao_modes(modes_w, omegas_w, fs_proc)
        _, _, _, ao_peaks_w = extract_ao_peaks(s_ao_w, fs_proc, float(inputs["prominence_factor"]), power=int(inputs["power_exp"]))
        if len(ao_peaks_w) > 0:
            ao_peaks_global = ao_peaks_w + start_idx_w
            all_ao_peaks.extend(ao_peaks_global.tolist())
            if len(ao_peaks_w) > 1:
                ao_intervals_w = np.diff(ao_peaks_w) / fs_proc * 1000.0
                ao_interval_times_w = (ao_peaks_w[:-1] + ao_peaks_w[1:]) / 2.0 / fs_proc + window_start + trim_start
                all_ao_intervals.extend(ao_intervals_w.tolist())
                all_ao_intervals_times.extend(ao_interval_times_w.tolist())

    elapsed_time = time.time() - started
    all_ao_peaks = np.asarray(all_ao_peaks, dtype=int)
    all_ao_intervals = np.asarray(all_ao_intervals, dtype=float)
    all_ao_intervals_times = np.asarray(all_ao_intervals_times, dtype=float)

    if sample_bad_mask_full_record is not None and show_sqa_overlay and len(all_ao_intervals_times) > 0:
        ao_interval_indices = (all_ao_intervals_times * fs_proc).astype(int)
        ao_good_mask = np.array([not sample_bad_mask_full_record[min(idx, len(sample_bad_mask_full_record) - 1)] for idx in ao_interval_indices], dtype=bool)
        all_ao_intervals = all_ao_intervals[ao_good_mask]
        all_ao_intervals_times = all_ao_intervals_times[ao_good_mask]

    save_messages = []
    file_label = inputs["file_label"]
    output_folder = inputs["output_folder"]
    if inputs["save_json_output"] and len(all_ao_peaks) > 0:
        global_peaks = all_ao_peaks + start_idx_global
        saved_file = save_peaks_to_json(global_peaks, fs_proc, file_label, output_folder)
        save_messages.append(f"AO Peaks saved to: {saved_file}")

    if inputs["save_ppg_json_output"] and inputs["beat_source"] in ("Detect from PPG raw", "Detect from PPG (SWT-MSP)") and len(ppg_peak_times_s) > 0:
        ppg_peak_times = ppg_peak_times_s[(ppg_peak_times_s >= float(trim_start)) & (ppg_peak_times_s < float(trim_end))]
        if len(ppg_peak_times) > 0:
            saved_file_ppg = save_peaks_seconds_to_json(ppg_peak_times, file_label, output_folder, peak_label="PPG")
            save_messages.append(f"PPG Peaks saved to: {saved_file_ppg}")

    # Calculate PTT using the high-correlation segment scanner if enabled
    shift_ppg_align = bool(inputs.get("shift_ppg_align", True))
    ptt_best_segment = None
    if shift_ppg_align:
        ptt_seconds, ptt_best_segment = _calculate_high_corr_ptt(all_ao_peaks + start_idx_global, ppg_peaks_ref_trim, fs_proc, float(inputs["ref_fs"]))
    else:
        ptt_seconds = 0.0
    
    # Store original unshifted peaks for physiological PTT computation and rendering comparison
    original_ppg_peaks_ref_trim = ppg_peaks_ref_trim.copy()
    original_ppg_peaks_full_trim = ppg_peaks_full_trim.copy()
    
    # Shift PPG peaks backward by PTT to align with SCG AO peaks
    ppg_peaks_ref_trim = ppg_peaks_ref_trim - int(ptt_seconds * float(inputs["ref_fs"]))
    ppg_peaks_full_trim = ppg_peaks_full_trim - int(ptt_seconds * fs_proc)
    
    # Filter out any peaks that become negative or out of bounds after shifting
    valid_ref_mask = ppg_peaks_ref_trim >= 0
    ppg_peaks_ref_trim = ppg_peaks_ref_trim[valid_ref_mask]
    original_ppg_peaks_ref_trim = original_ppg_peaks_ref_trim[valid_ref_mask]
    
    valid_full_mask = (ppg_peaks_full_trim >= 0) & (ppg_peaks_full_trim < len(scg_proc_trim))
    ppg_peaks_full_trim = ppg_peaks_full_trim[valid_full_mask]
    original_ppg_peaks_full_trim = original_ppg_peaks_full_trim[valid_full_mask]

    ppg_intervals_full = np.diff(ppg_peaks_full_trim) / fs_proc * 1000.0 if len(ppg_peaks_full_trim) > 1 else np.array([])
    ppg_interval_times_full = (
        (ppg_peaks_full_trim[:-1] + ppg_peaks_full_trim[1:]) / 2.0 / fs_proc + trim_start if len(ppg_peaks_full_trim) > 1 else np.array([])
    )

    detection_metrics_full = None
    if len(all_ao_peaks) > 0 and len(ppg_peaks_ref_trim) > 0:
        detection_metrics_full = compute_detection_metrics(all_ao_peaks + start_idx_global, ppg_peaks_ref_trim, fs_proc, float(inputs["ref_fs"]), tolerance_seconds=0.2, already_aligned=shift_ppg_align)

    ao_intervals_matched = np.array([])
    ppg_intervals_matched = np.array([])
    ao_centers_s = np.array([])
    ppg_centers_s = np.array([])
    iqr_removed_ao_centers_s = np.array([])
    iqr_removed_ppg_centers_s = np.array([])
    if len(all_ao_peaks) > 1 and len(ppg_peaks_full_trim) > 1:
        (
            ao_intervals_matched,
            ppg_intervals_matched,
            ao_centers_s,
            ppg_centers_s,
            iqr_removed_ao_centers_s,
            iqr_removed_ppg_centers_s,
        ) = match_intervals_by_time(all_ao_peaks, ppg_peaks_full_trim, fs_proc, apply_iqr=use_iqr_filter)

    ptt_metrics = None
    paper_metrics = None
    correlation = np.nan
    rmse = np.nan
    mae = np.nan
    mean_diff = np.nan
    std_diff = np.nan
    mean_intervals = np.array([])
    diff_intervals = np.array([])
    if len(ao_intervals_matched) > 0:
        correlation = np.corrcoef(ao_intervals_matched, ppg_intervals_matched)[0, 1] if len(ao_intervals_matched) > 1 else np.nan
        rmse = np.sqrt(np.mean((ao_intervals_matched - ppg_intervals_matched) ** 2))
        mae = np.mean(np.abs(ao_intervals_matched - ppg_intervals_matched))
        mean_intervals = (ao_intervals_matched + ppg_intervals_matched) / 2
        diff_intervals = ao_intervals_matched - ppg_intervals_matched
        mean_diff = np.mean(diff_intervals)
        std_diff = np.std(diff_intervals)
        paper_metrics = compute_paper_metrics(ao_intervals_matched, ppg_intervals_matched)
        ptt_metrics = compute_ptt_metrics(all_ao_peaks + start_idx_global, original_ppg_peaks_ref_trim, fs_proc, float(inputs["ref_fs"]))

    full_time_axis = np.arange(len(scg_proc_trim)) / fs_proc + trim_start if fs_proc > 0 else np.array([])
    if len(scg_raw_trim) == len(scg_proc_trim):
        scg_raw_display = scg_raw_trim
    else:
        scg_raw_display = signal.resample(scg_raw_trim, len(scg_proc_trim)) if len(scg_raw_trim) > 0 else np.array([])

    return {
        "elapsed_time": elapsed_time,
        "skipped_bad_windows": skipped_bad_windows,
        "num_windows": num_windows,
        "all_ao_peaks": all_ao_peaks,
        "all_ao_intervals": all_ao_intervals,
        "all_ao_intervals_times": all_ao_intervals_times,
        "scg_proc_trim": scg_proc_trim,
        "scg_raw_display": scg_raw_display,
        "full_time_axis": full_time_axis,
        "ppg_intervals_full": ppg_intervals_full,
        "ppg_interval_times_full": ppg_interval_times_full,
        "ppg_peaks_full_trim": ppg_peaks_full_trim,
        "original_ppg_peaks_full_trim": original_ppg_peaks_full_trim,
        "ppg_peaks_ref_trim": ppg_peaks_ref_trim,
        "ptt_seconds": ptt_seconds,
        "ptt_best_segment": ptt_best_segment,
        "sample_bad_mask_full_record": sample_bad_mask_full_record,
        "sqa_result_full_record": sqa_result_full_record,
        "detection_metrics_full": detection_metrics_full,
        "ao_intervals_matched": ao_intervals_matched,
        "ppg_intervals_matched": ppg_intervals_matched,
        "ao_centers_s": ao_centers_s,
        "ppg_centers_s": ppg_centers_s,
        "iqr_removed_ao_centers_s": iqr_removed_ao_centers_s,
        "iqr_removed_ppg_centers_s": iqr_removed_ppg_centers_s,
        "paper_metrics": paper_metrics,
        "ptt_metrics": ptt_metrics,
        "correlation": correlation,
        "rmse": rmse,
        "mae": mae,
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "mean_intervals": mean_intervals,
        "diff_intervals": diff_intervals,
        "save_messages": save_messages,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Subject metadata dialog
# ═══════════════════════════════════════════════════════════════════════════════

