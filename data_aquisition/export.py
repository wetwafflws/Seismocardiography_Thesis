import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

from .styling import PPG_SAMPLE_RATE, ML_TARGET_FS, ML_EXPORT_DIR
from .data_loader import save_peaks_to_json, format_timestamp


def export_subject_for_ml(
    df,
    meta_fields,
    ao_peaks_indices,
    fs_proc,
    output_base_dir,
    ppg_peak_times_s=None,
    ppg_raw=None,
    ppg_fs=None,
    ppg_key="PPG_Peaks",
):
    if df is None or df.empty:
        raise ValueError("No SCG data available for export.")

    patient_id = meta_fields.get("patient_id") or "subject"
    target_fs = int(meta_fields.get("target_fs", ML_TARGET_FS))

    if fs_proc and float(fs_proc) > 0:
        original_fs = float(fs_proc)
    else:
        _, inferred_fs = _compute_rate_from_ts(df["timestamp_ms"].to_numpy(dtype=float))
        original_fs = float(inferred_fs) if inferred_fs > 0 else float(target_fs)

    scg_x = np.nan_to_num(df["x_g"].to_numpy(dtype=float))
    scg_y = np.nan_to_num(df["y_g"].to_numpy(dtype=float))
    scg_z = np.nan_to_num(df["z_g"].to_numpy(dtype=float))

    if original_fs != target_fs:
        new_len = int(round(len(scg_x) * target_fs / original_fs))
        scg_x = signal.resample(scg_x, new_len)
        scg_y = signal.resample(scg_y, new_len)
        scg_z = signal.resample(scg_z, new_len)
    else:
        new_len = len(scg_x)

    start_ts_ms = float(df["timestamp_ms"].iloc[0])
    ts_ms = start_ts_ms + np.arange(new_len, dtype=float) * (1000.0 / float(target_fs))
    host_ts_ms = ts_ms.copy()

    beat_event = np.zeros(new_len, dtype=int)
    if ppg_peak_times_s is not None and len(ppg_peak_times_s) > 0:
        peak_idx = np.round(np.asarray(ppg_peak_times_s, dtype=float) * float(target_fs)).astype(int)
        peak_idx = peak_idx[(peak_idx >= 0) & (peak_idx < new_len)]
        beat_event[peak_idx] = 1

    ppg_raw_series = None
    if ppg_raw is not None and len(ppg_raw) > 0 and ppg_fs and float(ppg_fs) > 0:
        if float(ppg_fs) != float(target_fs):
            ppg_raw_series = signal.resample(np.asarray(ppg_raw, dtype=float), new_len)
        else:
            ppg_raw_series = np.asarray(ppg_raw, dtype=float)

    export_df = pd.DataFrame({
        "timestamp_ms": ts_ms,
        "host_time_ms": host_ts_ms,
        "x_g": scg_x,
        "y_g": scg_y,
        "z_g": scg_z,
        "ppg_raw": ppg_raw_series if ppg_raw_series is not None else [""] * new_len,
        "beat_event": beat_event,
    })

    session_start = meta_fields.get("session_start")
    try:
        session_dt = datetime.fromisoformat(session_start) if session_start else datetime.now()
    except ValueError:
        session_dt = datetime.now()

    date_dir = Path(output_base_dir) / session_dt.strftime("%Y-%m-%d")
    date_dir.mkdir(parents=True, exist_ok=True)
    csv_path = date_dir / f"{patient_id}.csv"
    meta_path = date_dir / f"{patient_id}_meta.json"

    conditions = meta_fields.get("cardiac_conditions") or ["Normal"]
    cond_str = ", ".join(conditions)

    meta_lines = [
        f"SCG/PPG Recording - {session_dt.strftime('%Y-%m-%d %H:%M:%S')}",
        f"patient_initials,{meta_fields.get('patient_initials', '')}",
        f"age,{meta_fields.get('age', '')}",
        f"sex,{meta_fields.get('sex', '')}",
        f"weight_kg,{meta_fields.get('weight_kg', '')}",
        f"height_cm,{meta_fields.get('height_cm', '')}",
        f"bmi,{meta_fields.get('bmi', '')}",
        f"cardiac_conditions,{cond_str}",
        f"notes,{meta_fields.get('notes', '')}",
        f"sample_rate_scg_hz,{target_fs}",
        f"sample_rate_ppg_hz,{meta_fields.get('sample_rate_ppg_hz', PPG_SAMPLE_RATE)}",
    ]

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        for line in meta_lines:
            handle.write(f"# {line}\n")
        export_df.to_csv(handle, index=False)

    meta_json = {
        "session_start": session_dt.isoformat(),
        "patient_initials": meta_fields.get("patient_initials", ""),
        "age": meta_fields.get("age"),
        "sex": meta_fields.get("sex"),
        "weight_kg": meta_fields.get("weight_kg"),
        "height_cm": meta_fields.get("height_cm"),
        "bmi": meta_fields.get("bmi"),
        "cardiac_conditions": conditions,
        "notes": meta_fields.get("notes", ""),
        "sample_rate_scg_hz": target_fs,
        "sample_rate_ppg_hz": meta_fields.get("sample_rate_ppg_hz", PPG_SAMPLE_RATE),
        "filter_enabled": meta_fields.get("filter_enabled"),
        "notch_50hz_enabled": meta_fields.get("notch_50hz_enabled"),
    }

    meta_json = {k: v for k, v in meta_json.items() if v not in (None, "")}
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(meta_json, handle, indent=2)

    if ppg_peak_times_s is not None and len(ppg_peak_times_s) > 0:
        ppg_times = [format_timestamp(float(sec)) for sec in ppg_peak_times_s]
        ppg_path = date_dir / f"{patient_id}-PPG.json"
        with ppg_path.open("w", encoding="utf-8") as handle:
            json.dump({ppg_key: ppg_times}, handle, indent=2)

    if ao_peaks_indices is not None and len(ao_peaks_indices) > 0:
        save_peaks_to_json(ao_peaks_indices, fs_proc, patient_id, output_dir="Saved_Peaks", peak_label="AO")

    return {"csv_path": str(csv_path), "meta_path": str(meta_path)}

