import numpy as np


def _iqr_inlier_mask(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return np.array([], dtype=bool)
    q1, q3 = np.percentile(values, [25, 75])
    iqr = q3 - q1
    if not np.isfinite(iqr) or iqr == 0:
        return np.ones(values.shape, dtype=bool)
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return (values >= lower) & (values <= upper)


def _estimate_peak_lag_samples(detected_peaks, reference_peaks, fs_ao, fs_ref):
    detected = np.asarray(detected_peaks, dtype=float)
    reference = np.asarray(reference_peaks, dtype=float)
    if detected.size == 0 or reference.size == 0:
        return 0.0

    detected_s = detected / float(fs_ao)
    reference_s = reference / float(fs_ref)
    min_lag_s = 0.05
    max_lag_s = 0.50
    if max_lag_s <= min_lag_s:
        return 0.0

    diffs = []
    for ref in reference_s:
        lo = ref - max_lag_s
        hi = ref - min_lag_s
        nearby = detected_s[(detected_s >= lo) & (detected_s <= hi)]
        if nearby.size:
            diffs.extend(nearby - ref)

    if len(diffs) == 0:
        return 0.0

    diffs = np.asarray(diffs, dtype=float)
    bin_width = 0.001
    diffs_int = np.round(diffs / bin_width).astype(int)
    offset = -int(diffs_int.min())
    counts = np.bincount(diffs_int + offset)
    best_lag = (int(np.argmax(counts)) - offset) * bin_width
    return float(best_lag)


def _ptt_window_samples(lag_seconds, tolerance_seconds=0.15):
    window_min = lag_seconds - float(tolerance_seconds)
    window_max = lag_seconds + float(tolerance_seconds)
    if window_min >= window_max:
        window_min = lag_seconds - float(tolerance_seconds)
        window_max = lag_seconds + float(tolerance_seconds)
    return window_min, window_max


def _match_peaks_by_lag(detected_peaks, reference_peaks, fs_ao, fs_ref, tolerance_seconds=0.15):
    detected = np.asarray(detected_peaks, dtype=float)
    reference = np.asarray(reference_peaks, dtype=float)
    if detected.size == 0 or reference.size == 0:
        return [], []

    detected = np.sort(detected)
    reference = np.sort(reference)
    detected_s = detected / float(fs_ao)
    reference_s = reference / float(fs_ref)
    lag_seconds = _estimate_peak_lag_samples(detected, reference, fs_ao, fs_ref)
    window_min, window_max = _ptt_window_samples(lag_seconds, tolerance_seconds)

    used = np.zeros(len(detected_s), dtype=bool)
    matched_detected = []
    matched_reference = []

    for ref_idx, ref in enumerate(reference_s):
        candidates = np.where((~used) & (detected_s - ref >= window_min) & (detected_s - ref <= window_max))[0]
        if len(candidates) == 0:
            continue
        closest_idx = candidates[np.argmin(np.abs(detected_s[candidates] - ref))]
        used[closest_idx] = True
        matched_detected.append(int(closest_idx))
        matched_reference.append(int(ref_idx))
    return matched_detected, matched_reference


def _calculate_high_corr_ptt(ao_peaks, ppg_peaks, fs_ao, fs_ref, window_secs=15.0):
    """Scan sliding windows to find the segment with the highest AO-AO vs PPG-PPG
    interval correlation. Both peak arrays are converted to seconds internally.
    Returns (ptt_seconds, best_segment_info) where best_segment_info has keys
    't_start', 't_end', 'corr' in absolute time, or None if no valid window found."""
    ao_peaks = np.asarray(ao_peaks, dtype=float)
    ppg_peaks = np.asarray(ppg_peaks, dtype=float)
    if ao_peaks.size < 2 or ppg_peaks.size < 2:
        return 0.0, None

    ao_s = np.sort(ao_peaks) / float(fs_ao)
    ppg_s = np.sort(ppg_peaks) / float(fs_ref)

    # Global PTT fallback: exclusive nearest-preceding-AO-peak lag across all data
    global_lags = []
    used_ao_g = np.zeros(len(ao_s), dtype=bool)
    for p in ppg_s:
        diffs = p - ao_s
        valid = np.where((diffs >= 0.05) & (diffs <= 0.60) & ~used_ao_g)[0]
        if len(valid) > 0:
            chosen = valid[np.argmin(diffs[valid])]
            global_lags.append(diffs[chosen])
            used_ao_g[chosen] = True
    global_ptt = float(np.median(global_lags)) if len(global_lags) >= 2 else 0.2

    total_duration = max(ao_s[-1], ppg_s[-1]) if ao_s.size > 0 and ppg_s.size > 0 else 0.0
    data_start = min(ao_s[0], ppg_s[0])        # start windows at first available data
    step_secs = 2.0

    best_corr = -1.0
    best_ptt = global_ptt
    best_t_start = None
    best_t_end = None

    t_start = data_start
    while t_start + window_secs <= total_duration:
        t_end = t_start + window_secs

        win_ao = ao_s[(ao_s >= t_start) & (ao_s < t_end)]
        win_ppg = ppg_s[(ppg_s >= t_start) & (ppg_s < t_end)]

        if len(win_ao) >= 6 and len(win_ppg) >= 6:
            # Beat-to-beat intervals (ms) and their midpoint times (s)
            ao_ivals = np.diff(win_ao) * 1000.0
            ppg_ivals = np.diff(win_ppg) * 1000.0
            ao_centers = (win_ao[:-1] + win_ao[1:]) / 2.0
            ppg_centers = (win_ppg[:-1] + win_ppg[1:]) / 2.0

            # Match each PPG interval to the nearest unmatched AO interval by center time.
            # Since both signals have the same heart rate, centres should be within
            # half an RR interval of each other.
            median_rr = float(np.median(ppg_ivals)) / 1000.0
            max_dt = min(0.55 * median_rr, 0.6) if median_rr > 0 else 0.6

            matched_ao_iv = []
            matched_ppg_iv = []
            used_ao = np.zeros(len(ao_centers), dtype=bool)
            for pi in range(len(ppg_centers)):
                dists = np.abs(ao_centers - ppg_centers[pi])
                dists[used_ao] = np.inf
                best_i = int(np.argmin(dists))
                if dists[best_i] <= max_dt:
                    matched_ao_iv.append(ao_ivals[best_i])
                    matched_ppg_iv.append(ppg_ivals[pi])
                    used_ao[best_i] = True

            if len(matched_ao_iv) >= 5:
                mao = np.array(matched_ao_iv)
                mppg = np.array(matched_ppg_iv)
                # Guard: skip windows where variance is too low (would give trivial r=1)
                if np.std(mao) > 1.5 and np.std(mppg) > 1.5:
                    corr = np.corrcoef(mao, mppg)[0, 1]
                    if np.isfinite(corr) and corr > best_corr:
                        best_corr = corr
                        # PTT: exclusive nearest-preceding-AO-peak lag, median
                        lags = []
                        used_ao_pk = np.zeros(len(win_ao), dtype=bool)
                        for p in win_ppg:
                            diffs = p - win_ao
                            valid = np.where((diffs >= 0.05) & (diffs <= 0.60) & ~used_ao_pk)[0]
                            if len(valid) > 0:
                                chosen = valid[np.argmin(diffs[valid])]
                                lags.append(diffs[chosen])
                                used_ao_pk[chosen] = True
                        if len(lags) >= 2:
                            best_ptt = float(np.median(lags))
                        best_t_start = t_start
                        best_t_end = t_end

        t_start += step_secs

    if best_corr >= 0.60 and best_t_start is not None:
        segment_info = {"t_start": best_t_start, "t_end": best_t_end, "corr": best_corr}
        return best_ptt, segment_info

    # Fall back to global PTT — no best segment to highlight
    return global_ptt, None


def compute_ptt_metrics(ao_peaks, ppg_peaks, fs_ao, fs_ref, tolerance_seconds=0.15):
    ao_peaks = np.asarray(ao_peaks, dtype=float)
    ppg_peaks = np.asarray(ppg_peaks, dtype=float)
    if ao_peaks.size == 0 or ppg_peaks.size == 0:
        return None

    ao_sorted = np.sort(ao_peaks)
    ppg_sorted = np.sort(ppg_peaks)
    ao_s = ao_sorted / float(fs_ao)
    ppg_s = ppg_sorted / float(fs_ref)
    matched_ao_idx, matched_ppg_idx = _match_peaks_by_lag(ao_sorted, ppg_sorted, fs_ao, fs_ref, tolerance_seconds)
    if len(matched_ao_idx) == 0:
        return None

    ptt_ms = (ppg_s[np.asarray(matched_ppg_idx)] - ao_s[np.asarray(matched_ao_idx)]) * 1000.0
    ao_intervals_ms = np.diff(ao_s) * 1000.0
    ao_interval_series = []
    ptt_series = []
    for ao_idx, ptt_value in zip(matched_ao_idx, ptt_ms):
        if ao_idx == 0:
            continue
        ao_interval_series.append(ao_intervals_ms[ao_idx - 1])
        ptt_series.append(ptt_value)

    ptt_corr = np.corrcoef(ptt_series, ao_interval_series)[0, 1] if len(ptt_series) > 1 else np.nan
    return {"mean_ptt_ms": float(np.mean(ptt_ms)), "std_ptt_ms": float(np.std(ptt_ms)), "ptt_rr_correlation": ptt_corr}


def match_intervals_by_time(ao_peaks, ref_peaks, fs, apply_iqr=False):
    ao_peaks = np.asarray(ao_peaks, dtype=float)
    ref_peaks = np.asarray(ref_peaks, dtype=float)

    if len(ao_peaks) < 2 or len(ref_peaks) < 2:
        return np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), np.array([])

    ao_intervals_ms = np.diff(ao_peaks) / fs * 1000.0
    ref_intervals_ms = np.diff(ref_peaks) / fs * 1000.0
    ao_centers_s = (ao_peaks[:-1] + ao_peaks[1:]) / 2.0 / fs
    ref_centers_s = (ref_peaks[:-1] + ref_peaks[1:]) / 2.0 / fs

    if len(ao_centers_s) == 0 or len(ref_centers_s) == 0:
        return np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), np.array([])

    median_ref_seconds = np.median(ref_intervals_ms) / 1000.0
    if not np.isfinite(median_ref_seconds) or median_ref_seconds <= 0:
        return np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), np.array([])

    max_time_diff = 0.5 * median_ref_seconds
    matched_ao = []
    matched_ref = []
    matched_ao_centers = []
    matched_ref_centers = []

    for idx, ao_center in enumerate(ao_centers_s):
        nearest_idx = int(np.argmin(np.abs(ref_centers_s - ao_center)))
        time_diff = abs(ref_centers_s[nearest_idx] - ao_center)
        if time_diff < max_time_diff:
            matched_ao.append(ao_intervals_ms[idx])
            matched_ref.append(ref_intervals_ms[nearest_idx])
            matched_ao_centers.append(ao_center)
            matched_ref_centers.append(ref_centers_s[nearest_idx])

    matched_ao = np.asarray(matched_ao, dtype=float)
    matched_ref = np.asarray(matched_ref, dtype=float)
    matched_ao_centers = np.asarray(matched_ao_centers, dtype=float)
    matched_ref_centers = np.asarray(matched_ref_centers, dtype=float)
    if matched_ao.size == 0 or matched_ref.size == 0:
        return np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), np.array([])

    removed_ao_centers = np.array([])
    removed_ref_centers = np.array([])
    if apply_iqr:
        ao_mask = _iqr_inlier_mask(matched_ao)
        ref_mask = _iqr_inlier_mask(matched_ref)
        keep_mask = ao_mask & ref_mask
        removed_ao_centers = matched_ao_centers[~keep_mask]
        removed_ref_centers = matched_ref_centers[~keep_mask]
    else:
        keep_mask = np.ones(matched_ao.shape, dtype=bool)

    return (
        matched_ao[keep_mask],
        matched_ref[keep_mask],
        matched_ao_centers[keep_mask],
        matched_ref_centers[keep_mask],
        removed_ao_centers,
        removed_ref_centers,
    )


def compute_paper_metrics(ao_intervals_ms, ref_intervals_ms):
    ao_intervals_ms = np.asarray(ao_intervals_ms, dtype=float)
    ref_intervals_ms = np.asarray(ref_intervals_ms, dtype=float)
    if len(ao_intervals_ms) == 0 or len(ref_intervals_ms) == 0:
        return None

    ao_hr = 60000.0 / ao_intervals_ms
    ref_hr = 60000.0 / ref_intervals_ms

    mean_scg_hr = float(np.mean(ao_hr))
    mean_ref_hr = float(np.mean(ref_hr))
    are = abs(mean_scg_hr - mean_ref_hr) / mean_ref_hr if mean_ref_hr != 0 else np.nan
    aae = float(np.mean(np.abs(ao_hr - ref_hr)))
    aaep = float(np.mean(np.abs(ao_hr - ref_hr) / ref_hr) * 100.0)

    diff_intervals = ao_intervals_ms - ref_intervals_ms
    bias = float(np.mean(diff_intervals))
    std_diff = float(np.std(diff_intervals))
    loa_upper = bias + 1.96 * std_diff
    loa_lower = bias - 1.96 * std_diff

    return {
        "ARE": are,
        "AAE": aae,
        "AAEP": aaep,
        "mean_scg_hr": mean_scg_hr,
        "mean_ref_hr": mean_ref_hr,
        "ba_bias": bias,
        "ba_upper_loa": loa_upper,
        "ba_lower_loa": loa_lower,
    }


