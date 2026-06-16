import numpy as np
from scipy import signal
from scipy.signal import hilbert, savgol_filter, butter, sosfilt
from scipy.stats import kurtosis


def _map_times_to_indices(time_axis_s: np.ndarray, event_times_s: np.ndarray) -> np.ndarray:
    if len(time_axis_s) == 0 or len(event_times_s) == 0:
        return np.array([], dtype=int)
    idx = np.searchsorted(time_axis_s, event_times_s)
    idx = np.clip(idx, 1, len(time_axis_s) - 1)
    prev_idx = idx - 1
    next_idx = idx
    prev_dt = np.abs(time_axis_s[prev_idx] - event_times_s)
    next_dt = np.abs(time_axis_s[next_idx] - event_times_s)
    chosen = np.where(next_dt < prev_dt, next_idx, prev_idx)
    return chosen.astype(int)


def resample_for_processing(raw_signal, fs_original, target_fs=500):
    if fs_original <= target_fs:
        return np.asarray(raw_signal), fs_original
    num_samples = int(len(raw_signal) * (target_fs / fs_original))
    return signal.resample(raw_signal, num_samples), target_fs


def apply_mti_filter(raw_signal):
    def mti_pass(sig, beta):
        return signal.lfilter([beta, -beta], [1, -beta], sig)

    x_beta1 = mti_pass(raw_signal, 0.9)
    x_beta2 = mti_pass(raw_signal, 0.99)
    y_filtered = x_beta2 - x_beta1
    y_detrended = signal.detrend(y_filtered)
    y_smoothed = signal.medfilt(y_detrended, kernel_size=5)
    return y_smoothed


def apply_scg_bandpass(raw_signal, fs, low_hz=1.0, high_hz=40.0):
    if fs <= 0:
        return raw_signal
    nyq = 0.5 * fs
    low = max(0.01, float(low_hz)) / nyq
    high = min(0.99 * nyq, float(high_hz)) / nyq
    if low >= high:
        return raw_signal
    sos = signal.butter(4, [low, high], btype="bandpass", output="sos")
    return signal.sosfiltfilt(sos, raw_signal)

def svmd(signal_in, max_alpha=2000, tau=0, tol=1e-6, stopc=3, init_omega=0):
    signal_in = np.array(signal_in).flatten()
    if len(signal_in) < 25:
        return np.empty((0, 0)), np.array([])
    if len(signal_in) % 2 > 0:
        signal_in = signal_in[:-1]
    if len(signal_in) < 25:
        return np.empty((0, 0)), np.array([])

    y = savgol_filter(signal_in, window_length=25, polyorder=8)
    signoise = signal_in - y

    save_T = len(signal_in)
    fs = 1.0

    T_half = save_T // 2
    f_mir = np.zeros(2 * save_T)
    f_mir_noise = np.zeros(2 * save_T)

    f_mir[0:T_half] = signal_in[T_half - 1 :: -1]
    f_mir_noise[0:T_half] = signoise[T_half - 1 :: -1]

    f_mir[T_half : save_T + T_half] = signal_in
    f_mir_noise[T_half : save_T + T_half] = signoise

    f_mir[save_T + T_half : 2 * save_T] = signal_in[save_T - 1 : T_half - 1 : -1]
    f_mir_noise[save_T + T_half : 2 * save_T] = signoise[save_T - 1 : T_half - 1 : -1]

    f = f_mir
    fnoise = f_mir_noise
    T = len(f)

    t = np.arange(1, T + 1) / T
    omega_freqs = t - 0.5 - 1.0 / T

    f_hat = np.fft.fftshift(np.fft.fft(f))
    f_hat_onesided = f_hat.copy()
    f_hat_onesided[0 : T // 2] = 0

    f_hat_n = np.fft.fftshift(np.fft.fft(fnoise))
    f_hat_n_onesided = f_hat_n.copy()
    f_hat_n_onesided[0 : T // 2] = 0

    noisepe = np.linalg.norm(f_hat_n_onesided, 2) ** 2

    N_max = 300
    omega_L = np.zeros(N_max)
    if init_omega == 0:
        omega_L[0] = 0.0
    else:
        omega_L[0] = np.sort(np.exp(np.log(fs) + (np.log(0.5) - np.log(fs)) * np.random.rand(1)))[0]

    minAlpha = 10
    Alpha = minAlpha

    n = 0
    m_val = 0
    SC2 = 0
    l = 0
    bf = 0

    BIC = []
    h_hat_Temp = []
    u_hat_Temp = []
    u_hat_i = []
    alpha_arr = []

    n2 = 0
    polm = []
    polm_temp = 1.0

    omega_d_Temp = []
    sigerror = []
    gamma = []
    normind = []

    lambda_arr = np.zeros((N_max, len(omega_freqs)), dtype=complex)
    u_hat_L = np.zeros((N_max, len(omega_freqs)), dtype=complex)

    while SC2 != 1:
        while Alpha < (max_alpha + 1):
            udiff = tol + np.finfo(float).eps
            while udiff > tol and n < N_max - 1:
                sum_h_hat = np.sum(h_hat_Temp, axis=0) if len(h_hat_Temp) > 0 else np.zeros(len(omega_freqs))
                sum_u_i = np.sum(u_hat_i, axis=0) if len(u_hat_i) > 0 else np.zeros(len(omega_freqs), dtype=complex)

                freq_diff = omega_freqs - omega_L[n]
                freq_diff_sq = freq_diff**2
                freq_diff_pow4 = freq_diff_sq**2
                alpha_sq = Alpha**2

                num_u = f_hat_onesided + (alpha_sq * freq_diff_pow4) * u_hat_L[n, :] + lambda_arr[n, :] / 2.0
                den_u = 1 + alpha_sq * freq_diff_pow4 * (1 + 2 * Alpha * freq_diff_sq) + sum_h_hat
                u_hat_L[n + 1, :] = num_u / den_u

                pos = slice(T // 2, T)
                mag_sq = np.abs(u_hat_L[n + 1, pos]) ** 2
                den_omega = np.sum(mag_sq)
                if den_omega > 0:
                    omega_L[n + 1] = np.dot(omega_freqs[pos], mag_sq) / den_omega
                else:
                    omega_L[n + 1] = omega_L[n]

                term1 = alpha_sq * freq_diff_pow4
                inner_paren = f_hat_onesided - u_hat_L[n + 1, :] - sum_u_i + lambda_arr[n, :] / 2.0
                num_tau = term1 * inner_paren
                den_tau = 1 + term1
                u_r_updated = num_tau / den_tau + sum_u_i

                lambda_arr[n + 1, :] = lambda_arr[n, :] + tau * (f_hat_onesided - u_hat_L[n + 1, :] - u_r_updated)

                udiff = np.finfo(float).eps
                diff_u = u_hat_L[n + 1, :] - u_hat_L[n, :]
                num_udiff = np.sum(diff_u * np.conj(diff_u)).real / T
                den_udiff = np.sum(u_hat_L[n, :] * np.conj(u_hat_L[n, :])).real / T

                if den_udiff > 0:
                    udiff += np.abs(num_udiff / den_udiff)
                udiff = np.abs(udiff)

                n += 1

            if abs(m_val - np.log(max_alpha)) > 1:
                m_val += 1
            else:
                m_val += 0.05
                bf += 1

            if bf >= 2:
                Alpha += 1

            if Alpha <= (max_alpha - 1):
                if bf == 1:
                    Alpha = max_alpha - 1
                else:
                    Alpha = np.exp(m_val)

                omega_L[0] = omega_L[n]
                temp_ud = u_hat_L[n, :].copy()
                n = 0
                lambda_arr = np.zeros((N_max, len(omega_freqs)), dtype=complex)
                u_hat_L = np.zeros((N_max, len(omega_freqs)), dtype=complex)
                u_hat_L[0, :] = temp_ud

        valid_omegas = omega_L[omega_L > 0]
        if len(valid_omegas) > 0:
            idx = max(0, min(n - 1, len(valid_omegas) - 1))
            omega_d_Temp.append(valid_omegas[idx])
        else:
            omega_d_Temp.append(0.0)

        u_hat_Temp.append(u_hat_L[n, :].copy())
        alpha_arr.append(Alpha)

        Alpha = minAlpha
        bf = 0

        if init_omega > 0:
            ii = 0
            while ii < 1 and n2 < 300:
                rand_omega = np.exp(np.log(fs) + (np.log(0.5) - np.log(fs)) * np.random.rand())
                checkp = np.abs(np.array(omega_d_Temp) - rand_omega)
                if len(checkp[checkp < 0.02]) <= 0:
                    ii = 1
                n2 += 1
            omega_L_start = rand_omega
        else:
            omega_L_start = 0.0

        lambda_arr = np.zeros((N_max, len(omega_freqs)), dtype=complex)
        gamma.append(1)

        h_hat_new = gamma[l] / ((alpha_arr[l] ** 2) * (omega_freqs - omega_d_Temp[l]) ** 4)
        h_hat_Temp.append(h_hat_new)
        u_hat_i.append(u_hat_Temp[l])

        sum_u_i = np.sum(u_hat_i, axis=0) if len(u_hat_i) > 0 else np.zeros(len(omega_freqs), dtype=complex)

        if stopc == 1:
            sigerror_val = np.linalg.norm(f_hat_onesided - sum_u_i, 2) ** 2
            sigerror.append(sigerror_val)
            if n2 >= 300 or sigerror[l] <= np.round(noisepe):
                SC2 = 1

        elif stopc == 2:
            sum_u_temp = np.sum(u_hat_Temp, axis=0)
            normind_val = (1 / T) * np.linalg.norm(sum_u_temp - f_hat_onesided, 2) ** 2 / ((1 / T) * np.linalg.norm(f_hat_onesided, 2) ** 2)
            normind.append(normind_val)
            if n2 >= 300 or normind[l] < 0.005:
                SC2 = 1

        elif stopc == 3:
            sigerror_val = np.linalg.norm(f_hat_onesided - sum_u_i, 2) ** 2
            sigerror.append(sigerror_val)
            BIC_val = 2 * T * np.log(sigerror[l]) + (3 * (l + 1)) * np.log(2 * T)
            BIC.append(BIC_val)
            if l > 0 and BIC[l] > BIC[l - 1]:
                SC2 = 1

        else:
            term = (4 * alpha_arr[l] * u_hat_i[l]) / (1 + 2 * alpha_arr[l] * (omega_freqs - omega_d_Temp[l]) ** 2)
            dot_prod = np.sum(term * np.conj(u_hat_i[l]))
            polm_val = np.abs(dot_prod)

            if l == 0:
                polm.append(polm_val)
                polm_temp = polm[0]
                polm[0] = 1.0
            else:
                polm.append(polm_val / polm_temp)

            if l > 0 and abs(polm[l] - polm[l - 1]) < 0.001:
                SC2 = 1

        u_hat_L = np.zeros((N_max, len(omega_freqs)), dtype=complex)
        omega_L = np.zeros(N_max)
        omega_L[0] = omega_L_start
        n = 0
        l += 1
        m_val = 0
        n2 = 0

    omega_final = np.array(omega_d_Temp)
    L = len(omega_final)
    u_hat = np.zeros((T, L), dtype=complex)

    for idx in range(L):
        u_hat[T // 2 : T, idx] = u_hat_Temp[idx][T // 2 : T]
        u_hat[1 : T // 2, idx] = np.conj(u_hat_Temp[idx][T // 2 + 1 : T][::-1])
        u_hat[0, idx] = np.conj(u_hat[-1, idx])

    u = np.zeros((L, T))
    for idx in range(L):
        u[idx, :] = np.real(np.fft.ifft(np.fft.ifftshift(u_hat[:, idx])))

    indic = np.argsort(omega_final)
    omega_final = omega_final[indic]
    u = u[indic, :]
    u_final = u[:, T // 4 : 3 * T // 4]
    return u_final, omega_final


def select_ao_modes(modes, omegas=None, fs=None, freq_cutoff_hz=100):
    if len(modes) == 0:
        return np.array([]), np.array([]), np.nan, np.array([], dtype=int)
    wfs = []
    for mode in modes:
        rms = np.sqrt(np.mean(mode**2))
        mav = np.mean(np.abs(mode))
        wfs.append(rms / mav if mav > 0 else 0.0)
    wfs = np.array(wfs)

    if omegas is not None and fs is not None and len(omegas) == len(modes):
        center_freq_hz = np.abs(omegas) * fs
        eligible_mask = center_freq_hz <= freq_cutoff_hz
    else:
        eligible_mask = np.ones(len(wfs), dtype=bool)

    if np.any(eligible_mask):
        wf_mean = np.mean(wfs[eligible_mask])
        selected_indices = np.where((wfs > wf_mean) & eligible_mask)[0]
    else:
        wf_mean = np.nan
        selected_indices = np.array([], dtype=int)

    if len(selected_indices) > 0:
        s_ao = np.sum(modes[selected_indices], axis=0)
    else:
        s_ao = np.zeros_like(modes[0])

    return s_ao, wfs, wf_mean, selected_indices


def extract_ao_peaks(s_ao, fs, prominence_factor=0.05, power=7):
    taper_window = signal.windows.tukey(len(s_ao), alpha=0.05)
    s_ao_tapered = s_ao * taper_window
    s_ao_7 = np.sign(s_ao_tapered) * np.abs(s_ao_tapered) ** power
    analytic_signal = signal.hilbert(s_ao_7)
    envelope = np.abs(analytic_signal)
    window_width = max(1, int(fs / 10))
    smoothed_env = np.convolve(envelope, np.ones(window_width) / window_width, mode="same")
    min_distance = int(0.4 * fs)
    prom_threshold = max(np.percentile(smoothed_env, 90) * prominence_factor, np.percentile(smoothed_env, 10))
    peaks, _ = signal.find_peaks(smoothed_env, distance=min_distance, prominence=prom_threshold)
    return s_ao_7, envelope, smoothed_env, peaks


def sqa_kurtosis(segment, threshold=7.0):
    return kurtosis(segment) > threshold


def sqa_zcr(segment, fs, low_hz=0.5, high_hz=5.0):
    zcr = np.sum(np.diff(np.sign(segment)) != 0) / (len(segment) / fs)
    return zcr < low_hz or zcr > high_hz


def sqa_flatline(segment, cv_thresh=0.01, diff_thresh=1e-4):
    cv = np.std(segment) / (np.abs(np.mean(segment)) + 1e-9)
    return cv < cv_thresh or np.max(np.abs(np.diff(segment))) < diff_thresh


def sqa_envelope(segment, threshold=2.5):
    env = np.abs(hilbert(segment))
    return (np.std(env) / (np.mean(env) + 1e-9)) > threshold


def _derive_rms_bounds(seg_rms, rms_low_percentile=20, rms_high_percentile=80, rms_low_mad_mult=2.0, rms_high_mad_mult=4.0):
    valid_rms = np.asarray(seg_rms, dtype=float)
    valid_rms = valid_rms[np.isfinite(valid_rms)]
    if len(valid_rms) == 0:
        return 1e-10, float("inf")

    rms_low_perc = float(np.percentile(valid_rms, rms_low_percentile))
    rms_high_perc = float(np.percentile(valid_rms, rms_high_percentile))
    rms_med = float(np.median(valid_rms))
    rms_mad = float(np.median(np.abs(valid_rms - rms_med)))

    rms_low_thr = max(rms_low_perc, rms_med - rms_low_mad_mult * rms_mad) if rms_mad > 1e-12 else rms_low_perc
    rms_high_thr = max(rms_high_perc, rms_med + rms_high_mad_mult * rms_mad) if rms_mad > 1e-12 else rms_high_perc * 3.0
    return float(rms_low_thr), float(rms_high_thr)


def sqa_rms(segment, rms_low_thr, rms_high_thr):
    seg_det = signal.detrend(np.asarray(segment, dtype=float))
    rms_value = float(np.sqrt(np.mean(seg_det ** 2)))
    return (rms_value < rms_low_thr) or (rms_value > rms_high_thr), rms_value


def sqa_combined(
    segment,
    fs,
    min_flags=2,
    kurt_thresh=7.0,
    zcr_low=0.5,
    zcr_high=5.0,
    cv_thresh=0.01,
    diff_thresh=1e-4,
    env_thresh=2.5,
    rms_low_thr=1e-10,
    rms_high_thr=float("inf"),
):
    rms_flag, _ = sqa_rms(segment, rms_low_thr, rms_high_thr)
    flags = [
        sqa_kurtosis(segment, kurt_thresh),
        sqa_zcr(segment, fs, zcr_low, zcr_high),
        sqa_flatline(segment, cv_thresh, diff_thresh),
        sqa_envelope(segment, env_thresh),
        rms_flag,
    ]
    return sum(flags) >= min_flags, flags


def combined_sqa_for_signal(
    signal_in,
    fs,
    segment_seconds=4.0,
    min_flags=2,
    kurt_thresh=7.0,
    zcr_low=0.5,
    zcr_high=5.0,
    cv_thresh=0.01,
    diff_thresh=1e-4,
    env_thresh=2.5,
    rms_low_percentile=20,
    rms_high_percentile=80,
    rms_low_mad_mult=2.0,
    rms_high_mad_mult=4.0,
):
    x = np.asarray(signal_in, dtype=float).flatten()
    n = len(x)
    if n == 0 or fs <= 0:
        return {
            "segment_starts": np.array([]),
            "segment_ends": np.array([]),
            "bad_mask": np.array([], dtype=bool),
            "flags": np.empty((0, 5), dtype=bool),
            "seg_rms": np.array([]),
            "rms_bounds": {"low": np.nan, "high": np.nan},
            "method": "combined",
        }

    seg_len = max(1, int(segment_seconds * fs))
    seg_starts = np.arange(0, n, seg_len)
    seg_ends = np.minimum(seg_starts + seg_len, n)

    seg_rms_all = []
    for s, e in zip(seg_starts, seg_ends):
        seg = x[s:e]
        if len(seg) < 16:
            seg_rms_all.append(np.nan)
            continue
        seg_rms_all.append(float(np.sqrt(np.mean(signal.detrend(seg) ** 2))))

    rms_low_thr, rms_high_thr = _derive_rms_bounds(
        seg_rms_all,
        rms_low_percentile=rms_low_percentile,
        rms_high_percentile=rms_high_percentile,
        rms_low_mad_mult=rms_low_mad_mult,
        rms_high_mad_mult=rms_high_mad_mult,
    )

    bad_mask = []
    flags_all = []
    for s, e, rms_value in zip(seg_starts, seg_ends, seg_rms_all):
        seg = x[s:e]
        if len(seg) < 16:
            bad_mask.append(True)
            flags_all.append([True, True, True, True, True])
            continue
        is_bad, flags = sqa_combined(
            seg,
            fs,
            min_flags=min_flags,
            kurt_thresh=kurt_thresh,
            zcr_low=zcr_low,
            zcr_high=zcr_high,
            cv_thresh=cv_thresh,
            diff_thresh=diff_thresh,
            env_thresh=env_thresh,
            rms_low_thr=rms_low_thr,
            rms_high_thr=rms_high_thr,
        )
        bad_mask.append(is_bad)
        flags_all.append(flags)

    return {
        "segment_starts": seg_starts,
        "segment_ends": seg_ends,
        "bad_mask": np.asarray(bad_mask, dtype=bool),
        "flags": np.asarray(flags_all, dtype=bool),
        "seg_rms": np.asarray(seg_rms_all, dtype=float),
        "rms_bounds": {"low": float(rms_low_thr), "high": float(rms_high_thr)},
        "method": "combined",
    }


def build_sample_bad_mask(signal_len, sqa_result):
    sample_bad = np.zeros(signal_len, dtype=bool)
    seg_starts = sqa_result.get("segment_starts", [])
    seg_ends = sqa_result.get("segment_ends", [])
    bad_mask = sqa_result.get("bad_mask", [])
    for s, e, is_bad in zip(seg_starts, seg_ends, bad_mask):
        sample_bad[int(s) : int(e)] = bool(is_bad)
    return sample_bad
