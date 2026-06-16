from __future__ import annotations

import csv
import json
import os
import serial
import serial.tools.list_ports
import sys
import time
import traceback
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PyQt5.QtCore import Qt, QRegExp, QTimer
from PyQt5.QtGui import QColor, QFont, QRegExpValidator
from PyQt5.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMainWindow, QFrame,
    QMessageBox, QPlainTextEdit, QPushButton, QProgressBar,
    QScrollArea, QSizePolicy, QSpinBox, QTabWidget, QTableWidget,
    QTableWidgetItem, QTextBrowser, QVBoxLayout, QWidget,
)
from scipy.signal import butter, iirnotch, filtfilt, sosfiltfilt, tf2sos, find_peaks, hilbert, savgol_filter, resample, sosfilt

from .styling import (
    WINDOW_SECS, SAMPLE_RATE, PPG_SAMPLE_RATE, WINDOW_N, WINDOW_PPG_N,
    BPM_HISTORY, MAX_PLOT_POINTS, BPF_LOW_HZ, BPF_HIGH_HZ,
    ADC_FULL_SCALE, ADC_ZERO_G, ADC_VREF, ADXL335_SENS_V_PER_G,
    ADC_COUNTS_PER_G, PPG_MAX_COUNTS, VALVE_CONDITIONS,
    BG, BG_PANEL, BG_CARD, BG_INPUT, BORDER, ACCENT, ACCENT2,
    GREEN, AMBER, MUTED, TEXT, TEXT_DIM, COLORS_SCG, LABEL_SCG,
    FONT_MONO, FONT_UI, STYLESHEET,
    REQUIRED_COLS, OPTIONAL_PPG_COL, DEFAULT_SEARCH_DIR, META_SUFFIX,
    ML_EXPORT_DIR, ML_TARGET_FS,
)
from .utils import make_plot_widget, raw_to_g, ppg_norm
from .widgets import MplCanvas, MplPlotWidget
from .hardware import SerialReader, ReaderThread, AsyncCSVWriter, RingBuffer
from .data_loader import (
    _read_csv_from_source, _resolve_meta_path, _read_metadata_for_csv,
    _get_csv_duration, _generate_metadata_html, _prepare_df, _compute_rate,
    _compute_rate_from_ts, _bandpass_ppg, _detect_ppg_peaks,
    _detect_ppg_peaks_swt_msp, format_timestamp,
    parse_timestamp_to_seconds, _build_peaks_payload, save_peaks_to_json,
    save_peaks_seconds_to_json,
)
from .export import export_subject_for_ml
from .processing import (
    resample_for_processing, apply_mti_filter, apply_scg_bandpass,
    svmd, select_ao_modes, extract_ao_peaks, sqa_kurtosis, sqa_zcr,
    sqa_flatline, sqa_envelope, sqa_rms, sqa_combined,
    combined_sqa_for_signal, build_sample_bad_mask,
    _map_times_to_indices,
)
from .metrics import (
    compute_ptt_metrics, match_intervals_by_time, compute_paper_metrics,
    _calculate_high_corr_ptt,
)
from .analysis import (
    AnalysisWorker, _current_ppg_info, _processing_signal,
    run_window_analysis, run_full_record_analysis, _clear_layout,
    _table_from_dataframe,
)
from .dialogs import SubjectDialog, ExportMlDialog


class RawScgSvmdWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Raw SCG SVMD")
        self.resize(1600, 1000)

        self.df = None
        self.raw_df = None
        self.meta_data = None
        self.meta_path_display = ""
        self.current_csv_path = ""
        self.file_label = "uploaded"
        self.scg_df = pd.DataFrame()
        self.beats_df = pd.DataFrame()
        self.ppg_df = pd.DataFrame()
        self.scg_raw = np.array([], dtype=float)
        self.scg_proc_full = np.array([], dtype=float)
        self.fs_proc = 0.0
        self.fs_infer = 0.0
        self.actual_hz = 0.0
        self.duration_s = 0.0
        self.max_t = 0.0
        self.t0_ms = 0.0
        self.beat_times_s = np.array([], dtype=float)
        self.ppg_info = {}
        self.window_result = None
        self.full_result = None
        self.worker = None

        # ── Capture Buffers & State ───────────────────────────────────────────
        self._rb_scg_x       = RingBuffer(WINDOW_N)
        self._rb_scg_y       = RingBuffer(WINDOW_N)
        self._rb_scg_z       = RingBuffer(WINDOW_N)
        self._rb_scg_ts      = RingBuffer(WINDOW_N, dtype=np.int64)
        self._rb_scg_hts     = RingBuffer(WINDOW_N, dtype=np.int64)   # host clock
        self._rb_ppg         = RingBuffer(WINDOW_PPG_N)
        self._rb_ppg_ts      = RingBuffer(WINDOW_PPG_N, dtype=np.int64)
        self._rb_ppg_hts     = RingBuffer(WINDOW_PPG_N, dtype=np.int64)

        self._dq_scg_x   = deque(maxlen=WINDOW_N)
        self._dq_scg_y   = deque(maxlen=WINDOW_N)
        self._dq_scg_z   = deque(maxlen=WINDOW_N)
        self._dq_scg_ts  = deque(maxlen=WINDOW_N)
        self._dq_scg_hts = deque(maxlen=WINDOW_N)

        self._beat_ts:       list[int] = []
        self._beat_hts:      list[int] = []
        self._beat_intervals: deque    = deque(maxlen=BPM_HISTORY)
        self._last_beat_ts:  int | None = None
        self._last_beat_hts: int | None = None

        self._beat_line_cache:   list[list[tuple]] = [[], [], []]
        self._beat_ts_snapshot:  list[int]         = []

        self._scg_host_clock_ms: float | None = None
        self._ppg_host_clock_ms: float | None = None
        self._use_host_time      = False

        self._sample_count   = 0
        self._parse_err_count = 0
        self._rate_count     = 0

        self._plot_dirty    = False
        self._segment_dirty = False

        self._filter_on  = False
        self._notch_on   = False
        self._artifact_rejection_on = False
        
        self._bpf_sos    = butter(2, [BPF_LOW_HZ, BPF_HIGH_HZ],
                                  btype='bandpass', fs=SAMPLE_RATE, output='sos')
        from scipy.signal import iirnotch, tf2sos as _tf2sos
        _b, _a           = iirnotch(50.0, Q=30, fs=SAMPLE_RATE)
        self._notch_sos  = _tf2sos(_b, _a)
        self._reset_filter_state()
        
        self._ar_win    = SAMPLE_RATE
        self._ar_buf_x  = np.zeros(self._ar_win, dtype=np.float64)
        self._ar_buf_y  = np.zeros(self._ar_win, dtype=np.float64)
        self._ar_buf_z  = np.zeros(self._ar_win, dtype=np.float64)
        self._ar_idx    = 0
        self._ar_full   = False
        self._ar_prev   = None
        self._ar_rejected_count = 0

        self._thread: ReaderThread | None = None
        self._reader: SerialReader | None = None

        self._is_recording       = False
        self._async_writer: AsyncCSVWriter | None = None
        self._record_path        = ""
        self._record_samples     = 0
        self._record_first_ts: int | None = None
        self._record_last_ts:  int | None = None
        self._record_elapsed     = 0
        self._session_start_dt:  datetime | None = None

        self._subject: dict | None = None

        # ── Capture Timers ────────────────────────────────────────────────────
        self._ingest_timer = QTimer(self)
        self._ingest_timer.timeout.connect(self._drain_serial)

        self._plot_timer = QTimer(self)
        self._plot_timer.timeout.connect(self._on_plot_timer)
        self._plot_timer.start(40)   # 25 fps

        self._rate_timer = QTimer(self)
        self._rate_timer.timeout.connect(self._update_rate)

        self._rec_timer = QTimer(self)
        self._rec_timer.timeout.connect(self._tick_rec_timer)

        self._build_ui()
        self._connect_signals()
        self._refresh_workspace_files()

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        root_layout = QHBoxLayout(root)
        root_layout.setContentsMargins(10, 10, 10, 10)
        root_layout.setSpacing(10)

        sidebar_area = QScrollArea()
        sidebar_area.setWidgetResizable(True)
        sidebar_container = QWidget()
        self.sidebar_layout = QVBoxLayout(sidebar_container)
        self.sidebar_layout.setSpacing(12)
        self.sidebar_layout.setContentsMargins(8, 8, 8, 8)
        sidebar_area.setWidget(sidebar_container)
        sidebar_area.setMinimumWidth(360)
        sidebar_area.setMaximumWidth(440)
        root_layout.addWidget(sidebar_area)

        self.tabs = QTabWidget()
        root_layout.addWidget(self.tabs, stretch=1)

        self._build_sidebar_controls()
        self._build_tabs()

    def _build_sidebar_controls(self):
        source_group = QGroupBox("Data Source")
        source_layout = QVBoxLayout(source_group)
        self.source_mode = QComboBox()
        self.source_mode.addItems(["Workspace CSV", "Open CSV"])
        source_layout.addWidget(self.source_mode)

        self.search_dir_edit = QLineEdit(DEFAULT_SEARCH_DIR)
        self.refresh_files_button = QPushButton("Refresh Workspace Files")
        source_layout.addWidget(QLabel("Search folder"))
        source_layout.addWidget(self.search_dir_edit)
        source_layout.addWidget(self.refresh_files_button)

        self.date_combo = QComboBox()
        source_layout.addWidget(QLabel("Workspace Date folder"))
        source_layout.addWidget(self.date_combo)

        self.file_combo = QComboBox()
        source_layout.addWidget(QLabel("Workspace CSV file"))
        source_layout.addWidget(self.file_combo)

        self.open_path_edit = QLineEdit()
        self.browse_button = QPushButton("Browse CSV...")
        source_layout.addWidget(QLabel("Open CSV path"))
        source_layout.addWidget(self.open_path_edit)
        source_layout.addWidget(self.browse_button)

        self.load_button = QPushButton("Load Selected CSV")
        source_layout.addWidget(self.load_button)
        self.sidebar_layout.addWidget(source_group)

        params_group = QGroupBox("Analysis Settings")
        params_form = QFormLayout(params_group)
        self.expected_hz_spin = QDoubleSpinBox(); self.expected_hz_spin.setRange(1.0, 10000.0); self.expected_hz_spin.setValue(256.0); self.expected_hz_spin.setDecimals(2)
        self.override_fs_check = QCheckBox("Override inferred sample rate")
        self.override_hz_spin = QDoubleSpinBox(); self.override_hz_spin.setRange(1.0, 10000.0); self.override_hz_spin.setValue(256.0); self.override_hz_spin.setDecimals(2)
        self.preprocessing_mode = QComboBox(); self.preprocessing_mode.addItems(["MTI + Detrend + Median", "Bandpass 1-40 Hz", "None"]); self.preprocessing_mode.setCurrentText("Bandpass 1-40 Hz")
        self.target_fs_spin = QSpinBox(); self.target_fs_spin.setRange(50, 2000); self.target_fs_spin.setValue(256); self.target_fs_spin.setSingleStep(50)
        self.trim_start_spin = QDoubleSpinBox(); self.trim_start_spin.setRange(0.0, 1e9); self.trim_start_spin.setDecimals(3); self.trim_start_spin.setValue(0.0)
        self.trim_end_spin = QDoubleSpinBox(); self.trim_end_spin.setRange(0.0, 1e9); self.trim_end_spin.setDecimals(3); self.trim_end_spin.setValue(0.0)
        self.window_start_spin = QDoubleSpinBox(); self.window_start_spin.setRange(0.0, 1e9); self.window_start_spin.setDecimals(3); self.window_start_spin.setValue(0.0)
        self.window_size_spin = QDoubleSpinBox(); self.window_size_spin.setRange(0.5, 60.0); self.window_size_spin.setDecimals(2); self.window_size_spin.setValue(10.0)
        params_form.addRow("Expected sample rate (Hz)", self.expected_hz_spin)
        params_form.addRow(self.override_fs_check, self.override_hz_spin)
        params_form.addRow("Preprocessing", self.preprocessing_mode)
        params_form.addRow("Processing sample rate (Hz)", self.target_fs_spin)
        params_form.addRow("Trim start (s)", self.trim_start_spin)
        params_form.addRow("Trim end (s)", self.trim_end_spin)
        params_form.addRow("Window start (s)", self.window_start_spin)
        params_form.addRow("Window size (s)", self.window_size_spin)
        self.sidebar_layout.addWidget(params_group)

        sqa_group = QGroupBox("SQA / Thresholds")
        sqa_form = QFormLayout(sqa_group)
        self.show_sqa_overlay = QCheckBox("Enable SQA overlay"); self.show_sqa_overlay.setChecked(False)
        self.sqa_segment_spin = QSpinBox(); self.sqa_segment_spin.setRange(3, 5); self.sqa_segment_spin.setValue(4)
        self.min_flags_spin = QSpinBox(); self.min_flags_spin.setRange(1, 5); self.min_flags_spin.setValue(2)
        self.kurt_thresh_spin = QDoubleSpinBox(); self.kurt_thresh_spin.setRange(3.0, 20.0); self.kurt_thresh_spin.setValue(7.0); self.kurt_thresh_spin.setSingleStep(0.5)
        self.zcr_low_spin = QDoubleSpinBox(); self.zcr_low_spin.setRange(0.1, 2.0); self.zcr_low_spin.setValue(0.5); self.zcr_low_spin.setSingleStep(0.1)
        self.zcr_high_spin = QDoubleSpinBox(); self.zcr_high_spin.setRange(2.0, 20.0); self.zcr_high_spin.setValue(5.0); self.zcr_high_spin.setSingleStep(0.5)
        self.env_thresh_spin = QDoubleSpinBox(); self.env_thresh_spin.setRange(1.0, 5.0); self.env_thresh_spin.setValue(2.5); self.env_thresh_spin.setSingleStep(0.1)
        self.rms_low_percentile_spin = QSpinBox(); self.rms_low_percentile_spin.setRange(5, 30); self.rms_low_percentile_spin.setValue(20)
        self.rms_high_percentile_spin = QSpinBox(); self.rms_high_percentile_spin.setRange(70, 95); self.rms_high_percentile_spin.setValue(80)
        self.rms_low_mad_spin = QDoubleSpinBox(); self.rms_low_mad_spin.setRange(0.5, 4.0); self.rms_low_mad_spin.setValue(2.0); self.rms_low_mad_spin.setSingleStep(0.25)
        self.rms_high_mad_spin = QDoubleSpinBox(); self.rms_high_mad_spin.setRange(2.0, 8.0); self.rms_high_mad_spin.setValue(4.0); self.rms_high_mad_spin.setSingleStep(0.25)
        self.exclude_bad_windows_check = QCheckBox("Skip very noisy windows"); self.exclude_bad_windows_check.setChecked(True)
        self.use_iqr_filter_check = QCheckBox("Apply IQR outlier filtering"); self.use_iqr_filter_check.setChecked(True)
        self.bad_window_fraction_spin = QDoubleSpinBox(); self.bad_window_fraction_spin.setRange(0.30, 0.95); self.bad_window_fraction_spin.setValue(0.60); self.bad_window_fraction_spin.setSingleStep(0.05)
        for label, widget in [
            ("Enable SQA", self.show_sqa_overlay),
            ("SQA segment length (s)", self.sqa_segment_spin),
            ("Min flags to reject", self.min_flags_spin),
            ("Kurtosis threshold", self.kurt_thresh_spin),
            ("ZCR low bound (Hz)", self.zcr_low_spin),
            ("ZCR high bound (Hz)", self.zcr_high_spin),
            ("Envelope CV threshold", self.env_thresh_spin),
            ("RMS low percentile", self.rms_low_percentile_spin),
            ("RMS high percentile", self.rms_high_percentile_spin),
            ("RMS low MAD multiplier", self.rms_low_mad_spin),
            ("RMS high MAD multiplier", self.rms_high_mad_spin),
            ("Skip noisy windows", self.exclude_bad_windows_check),
            ("Apply IQR filter", self.use_iqr_filter_check),
            ("Skip if bad fraction >=", self.bad_window_fraction_spin),
        ]:
            sqa_form.addRow(label, widget)
        self.sidebar_layout.addWidget(sqa_group)

        svmd_group = QGroupBox("SVMD / PPG / Output")
        svmd_form = QFormLayout(svmd_group)
        self.svmd_alpha_spin = QSpinBox(); self.svmd_alpha_spin.setRange(100, 2000); self.svmd_alpha_spin.setValue(260)
        self.prominence_spin = QDoubleSpinBox(); self.prominence_spin.setRange(0.01, 0.30); self.prominence_spin.setValue(0.05); self.prominence_spin.setSingleStep(0.01)
        self.power_spin = QSpinBox(); self.power_spin.setRange(3, 9); self.power_spin.setValue(7)
        self.beat_source_combo = QComboBox(); self.beat_source_combo.addItems(["Use CSV beat_event", "Detect from PPG raw", "Detect from PPG (SWT-MSP)"]) ; self.beat_source_combo.setCurrentText("Detect from PPG raw")
        self.ppg_bp_low_spin = QDoubleSpinBox(); self.ppg_bp_low_spin.setRange(0.1, 10.0); self.ppg_bp_low_spin.setValue(0.5); self.ppg_bp_low_spin.setSingleStep(0.1)
        self.ppg_bp_high_spin = QDoubleSpinBox(); self.ppg_bp_high_spin.setRange(1.0, 20.0); self.ppg_bp_high_spin.setValue(8.0); self.ppg_bp_high_spin.setSingleStep(0.5)
        self.ppg_max_bpm_spin = QDoubleSpinBox(); self.ppg_max_bpm_spin.setRange(60.0, 300.0); self.ppg_max_bpm_spin.setValue(200.0); self.ppg_max_bpm_spin.setSingleStep(10.0)
        self.ppg_prom_spin = QDoubleSpinBox(); self.ppg_prom_spin.setRange(0.0, 1.0); self.ppg_prom_spin.setValue(0.3); self.ppg_prom_spin.setSingleStep(0.01)
        self.save_json_check = QCheckBox("Save AO Peaks to JSON")
        self.save_ppg_json_check = QCheckBox("Save PPG Peaks to JSON")
        self.shift_ppg_check = QCheckBox("Shift PPG peaks (PTT alignment)")
        self.shift_ppg_check.setChecked(True)
        self.output_folder_edit = QLineEdit("Saved_Peaks")
        for label, widget in [
            ("SVMD alpha", self.svmd_alpha_spin),
            ("Peak prominence", self.prominence_spin),
            ("Power exponent", self.power_spin),
            ("Beat reference", self.beat_source_combo),
            ("PPG bandpass low (Hz)", self.ppg_bp_low_spin),
            ("PPG bandpass high (Hz)", self.ppg_bp_high_spin),
            ("Max BPM for peak distance", self.ppg_max_bpm_spin),
            ("PPG peak prominence factor", self.ppg_prom_spin),
            ("Save AO JSON", self.save_json_check),
            ("Save PPG JSON", self.save_ppg_json_check),
            ("Shift PPG to SCG", self.shift_ppg_check),
            ("Output folder", self.output_folder_edit),
        ]:
            svmd_form.addRow(label, widget)
        self.sidebar_layout.addWidget(svmd_group)

        actions_group = QGroupBox("Actions")
        actions_layout = QVBoxLayout(actions_group)
        self.preview_button = QPushButton("Refresh Preview")
        self.run_window_button = QPushButton("Run Window Analysis")
        self.run_full_button = QPushButton("Analyze Full Record")
        actions_layout.addWidget(self.preview_button)
        actions_layout.addWidget(self.run_window_button)
        actions_layout.addWidget(self.run_full_button)
        self.batch_export_button = QPushButton("Batch Export >=")
        self.batch_min_seconds_spin = QDoubleSpinBox()
        self.batch_min_seconds_spin.setRange(1.0, 1e6)
        self.batch_min_seconds_spin.setDecimals(1)
        self.batch_min_seconds_spin.setValue(300.0)
        self.batch_min_seconds_spin.setSuffix(" s")
        batch_row = QHBoxLayout()
        batch_row.addWidget(self.batch_export_button)
        batch_row.addWidget(self.batch_min_seconds_spin)
        actions_layout.addLayout(batch_row)
        self.batch_full_button = QPushButton("Batch Full Analysis")
        self.batch_save_csv_check = QCheckBox("Save recap CSV")
        self.batch_save_csv_check.setChecked(False)
        self.batch_full_status = QLabel("")
        self.batch_full_status.setStyleSheet(f"color:{TEXT_DIM};font-size:10px;")
        actions_layout.addWidget(self.batch_full_button)
        actions_layout.addWidget(self.batch_save_csv_check)
        actions_layout.addWidget(self.batch_full_status)
        self.batch_export_status = QLabel("")
        self.batch_export_status.setStyleSheet(f"color:{TEXT_DIM};font-size:10px;")
        actions_layout.addWidget(self.batch_export_status)
        self.progress_bar = QProgressBar(); self.progress_bar.setRange(0, 100)
        self.status_label = QLabel("Ready")
        actions_layout.addWidget(self.progress_bar)
        actions_layout.addWidget(self.status_label)
        self.sidebar_layout.addWidget(actions_group)
        self.sidebar_layout.addStretch(1)

    def _build_tabs(self):
        self.capture_tab = QWidget()
        self.overview_tab = QWidget()
        self.window_tab = QWidget()
        self.full_tab = QWidget()
        self.batch_tab = QWidget()
        self.logs_tab = QWidget()
        self.tabs.addTab(self.capture_tab, "Real-time Capture")
        self.tabs.addTab(self.overview_tab, "Overview")
        self.tabs.addTab(self.window_tab, "Window Analysis")
        self.tabs.addTab(self.full_tab, "Full Record")
        self.tabs.addTab(self.batch_tab, "Batch Recap")
        self.tabs.addTab(self.logs_tab, "Logs")

        # ── Capture Tab Layout ────────────────────────────────────────────────
        capture_layout = QHBoxLayout(self.capture_tab)
        capture_layout.setContentsMargins(10, 10, 10, 10)
        capture_layout.setSpacing(10)
        capture_layout.addWidget(self._build_plots_panel(), stretch=1)
        sidebar = self._build_sidebar()
        sidebar.setFixedWidth(230)
        capture_layout.addWidget(sidebar)

        overview_hbox = QHBoxLayout(self.overview_tab)
        overview_hbox.setContentsMargins(10, 10, 10, 10)
        overview_hbox.setSpacing(12)

        self.workspace_summary_view = QTextBrowser()
        self.workspace_summary_view.setReadOnly(True)
        self.workspace_summary_view.setOpenLinks(False)
        self.workspace_summary_view.setMinimumWidth(680)
        overview_hbox.addWidget(self.workspace_summary_view, stretch=3)

        active_panel = QWidget()
        active_layout = QVBoxLayout(active_panel)
        active_layout.setContentsMargins(0, 0, 0, 0)
        active_layout.setSpacing(8)

        metrics_row = QHBoxLayout()
        self.metric_samples = QLabel("SCG Samples: -")
        self.metric_beats = QLabel("PPG Beats: -")
        self.metric_rate = QLabel("Actual Rate: -")
        self.metric_error = QLabel("Rate Error: -")
        for widget in [self.metric_samples, self.metric_beats, self.metric_rate, self.metric_error]:
            metrics_row.addWidget(widget)
        metrics_row.addStretch(1)
        active_layout.addLayout(metrics_row)

        self.metadata_text = QTextBrowser(); self.metadata_text.setReadOnly(True)
        self.metadata_text.setMinimumHeight(200)
        self.metadata_text.setMaximumHeight(280)
        active_layout.addWidget(self.metadata_text)

        self.ppg_preview_plot = MplPlotWidget("Processed PPG and Detected Peaks", width=9, height=3.5, dpi=100)
        active_layout.addWidget(self.ppg_preview_plot, stretch=1)

        overview_hbox.addWidget(active_panel, stretch=2)

        batch_layout = QVBoxLayout(self.batch_tab)
        batch_layout.setContentsMargins(10, 10, 10, 10)
        batch_layout.setSpacing(8)
        batch_layout.addWidget(QLabel("Batch Full Analysis Recap"))
        self.batch_recap_view = QTextBrowser()
        self.batch_recap_view.setReadOnly(True)
        self.batch_recap_view.setOpenLinks(False)
        batch_layout.addWidget(self.batch_recap_view)

        window_root_layout = QVBoxLayout(self.window_tab)
        self.window_scroll_area = QScrollArea()
        self.window_scroll_area.setWidgetResizable(True)
        self.window_scroll_area.setFrameShape(QFrame.NoFrame)
        self.window_scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        window_root_layout.addWidget(self.window_scroll_area)

        window_container = QWidget()
        window_layout = QVBoxLayout(window_container)
        window_layout.setSpacing(18)
        window_layout.setContentsMargins(4, 4, 12, 12)
        self.window_scroll_area.setWidget(window_container)

        self.window_raw_plot = MplPlotWidget("1. Raw SCG Signal", width=11, height=3.0, dpi=100)
        self.window_filtered_plot = MplPlotWidget("2. Filtered SCG Signal", width=11, height=3.0, dpi=100, sharex=self.window_raw_plot.axes)
        self.window_decomposed_plot = MplPlotWidget("3. SVMD Decomposed Modes", width=11, height=5.0, dpi=100, sharex=self.window_raw_plot.axes)
        self.window_reconstructed_plot = MplPlotWidget("4. Reconstructed AO Signal", width=11, height=3.0, dpi=100, sharex=self.window_raw_plot.axes)
        self.window_power7_plot = MplPlotWidget("5. Reconstructed Signal after 7th Power", width=11, height=3.0, dpi=100, sharex=self.window_raw_plot.axes)
        self.window_detected_power7_plot = MplPlotWidget("6. Detected Peaks at 7th Power (Envelope)", width=11, height=3.0, dpi=100, sharex=self.window_raw_plot.axes)
        self.window_peaks_original_plot = MplPlotWidget("7. Original SCG Signal with Detected Peaks", width=11, height=3.0, dpi=100, sharex=self.window_raw_plot.axes)

        self.window_metrics_table = QTableWidget()
        self.window_metrics_table.setMinimumHeight(180)

        window_layout.addWidget(self.window_raw_plot)
        window_layout.addWidget(self.window_filtered_plot)
        window_layout.addWidget(self.window_decomposed_plot)
        window_layout.addWidget(self.window_reconstructed_plot)
        window_layout.addWidget(self.window_power7_plot)
        window_layout.addWidget(self.window_detected_power7_plot)
        window_layout.addWidget(self.window_peaks_original_plot)
        window_layout.addWidget(self.window_metrics_table)

        full_root_layout = QVBoxLayout(self.full_tab)
        self.full_scroll_area = QScrollArea()
        self.full_scroll_area.setWidgetResizable(True)
        self.full_scroll_area.setFrameShape(QFrame.NoFrame)
        self.full_scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        full_root_layout.addWidget(self.full_scroll_area)

        full_container = QWidget()
        self.full_layout = QVBoxLayout(full_container)
        self.full_layout.setSpacing(18)
        self.full_layout.setContentsMargins(4, 4, 12, 12)
        self.full_scroll_area.setWidget(full_container)

        self.full_raw_plot = MplPlotWidget("Raw SCG with AO Peaks", width=11, height=4.0, dpi=100)
        self.full_proc_plot = MplPlotWidget("Processed SCG with AO Peaks and PPG Beats", width=11, height=4.0, dpi=100, sharex=self.full_raw_plot.axes)
        self.full_ppg_plot = MplPlotWidget("Processed PPG with Peaks", width=11, height=4.0, dpi=100, sharex=self.full_raw_plot.axes)
        self.full_interval_plot = MplPlotWidget("PPG-PPG and AO-AO Intervals", width=11, height=4.0, dpi=100, sharex=self.full_raw_plot.axes)
        self.full_ba_plot = MplPlotWidget("Bland-Altman Plot", width=11, height=4.0, dpi=100)
        self.full_corr_plot = MplPlotWidget("AO-AO vs PPG-PPG Intervals", width=11, height=4.0, dpi=100)
        self.full_shift_plot = MplPlotWidget("PPG Peak Shift Alignment (Before vs After)", width=11, height=4.0, dpi=100)
        self.full_metrics_table = QTableWidget(); self.full_metrics_table.setMinimumHeight(170)
        self.detect_metrics_table = QTableWidget(); self.detect_metrics_table.setMinimumHeight(170)
        self.detection_errors_table = QTableWidget(); self.detection_errors_table.setMinimumHeight(170)
        self.iqr_table = QTableWidget(); self.iqr_table.setMinimumHeight(150)
        for plot in [self.full_raw_plot, self.full_proc_plot, self.full_ppg_plot, self.full_interval_plot, self.full_ba_plot, self.full_corr_plot, self.full_shift_plot]:
            self.full_layout.addWidget(plot)
        self.full_layout.addWidget(QLabel("Interval Metrics"))
        self.full_layout.addWidget(self.full_metrics_table)
        self.full_layout.addWidget(QLabel("Detection Metrics"))
        self.full_layout.addWidget(self.detect_metrics_table)
        self.full_layout.addWidget(QLabel("Detection Errors"))
        self.full_layout.addWidget(self.detection_errors_table)
        self.full_layout.addWidget(QLabel("Removed Intervals"))
        self.full_layout.addWidget(self.iqr_table)

        export_group = QGroupBox("ML Export")
        export_layout = QHBoxLayout(export_group)
        export_layout.setSpacing(10)
        self.export_ml_button = QPushButton("Export for ML")
        self.export_ml_button.setEnabled(False)
        self.export_ml_status = QLabel("")
        self.export_ml_status.setStyleSheet(f"color:{TEXT_DIM};font-size:10px;")
        export_layout.addWidget(self.export_ml_button)
        export_layout.addWidget(self.export_ml_status, stretch=1)
        self.full_layout.addWidget(export_group)

        self.full_layout.addStretch(1)

        logs_layout = QVBoxLayout(self.logs_tab)
        self.log_text = QPlainTextEdit(); self.log_text.setReadOnly(True)
        logs_layout.addWidget(self.log_text)

    def _build_plots_panel(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        hdr = QHBoxLayout()
        t = QLabel("SEISMOCARDIOGRAM")
        t.setObjectName("section_title")
        hdr.addWidget(t)
        hdr.addStretch()
        for label, color in zip(LABEL_SCG, COLORS_SCG):
            d = QLabel(f"● {label}")
            d.setStyleSheet(f"color:{color};font-size:10px;margin-left:6px;")
            hdr.addWidget(d)
        layout.addLayout(hdr)

        self._plots:  list[pg.PlotWidget]   = []
        self._curves: list[pg.PlotDataItem] = []

        for axis_name, color in zip(["X AXIS", "Y AXIS", "Z AXIS"], COLORS_SCG):
            pw = make_plot_widget(axis_name)
            pw.setXRange(-WINDOW_SECS, 0, padding=0)
            pw.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            curve = pw.plot([], [], pen=pg.mkPen(color, width=1.5, cosmetic=True))
            self._plots.append(pw)
            self._curves.append(curve)
            layout.addWidget(pw)

        hdr2 = QHBoxLayout()
        t2 = QLabel("PHOTOPLETHYSMOGRAM")
        t2.setObjectName("section_title")
        t2.setStyleSheet(f"color:{ACCENT2};font-size:11px;font-weight:bold;letter-spacing:3px;")
        hdr2.addWidget(t2)
        hdr2.addStretch()
        layout.addLayout(hdr2)

        self._ppg_plot = make_plot_widget("PPG WAVEFORM")
        self._ppg_plot.setXRange(-WINDOW_SECS, 0, padding=0)
        self._ppg_plot.setYRange(0.0, 1.0, padding=0.02)
        self._ppg_plot.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._ppg_curve = self._ppg_plot.plot(
            [], [], pen=pg.mkPen(ACCENT2, width=1.5, cosmetic=True))
        layout.addWidget(self._ppg_plot)

        seg_hdr = QLabel("LAST BEAT SEGMENT")
        seg_hdr.setObjectName("section_title")
        seg_hdr.setStyleSheet(f"color:{AMBER};font-size:11px;font-weight:bold;letter-spacing:3px;")
        layout.addWidget(seg_hdr)

        self._segment_plot = make_plot_widget("BEAT SEGMENT")
        self._segment_plot.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._segment_plot.getAxis('bottom').setLabel('time (s)')
        self._segment_plot.showGrid(x=True, y=True, alpha=0.15)
        self._segment_curves: list[pg.PlotDataItem] = []
        for color in COLORS_SCG:
            self._segment_curves.append(
                self._segment_plot.plot([], [],
                    pen=pg.mkPen(color, width=1.5, cosmetic=True))
            )
        layout.addWidget(self._segment_plot)

        return w

    def _build_sidebar(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        inner = QWidget()
        layout = QVBoxLayout(inner)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(8)

        bpm_card = QFrame(); bpm_card.setObjectName("card")
        bl = QVBoxLayout(bpm_card); bl.setContentsMargins(14, 12, 14, 12); bl.setSpacing(2)
        bpm_title = QLabel("HEART RATE"); bpm_title.setObjectName("stat_label")
        self._bpm_label = QLabel("--"); self._bpm_label.setObjectName("bpm_value")
        self._bpm_label.setAlignment(Qt.AlignCenter)
        bpm_unit = QLabel("BPM"); bpm_unit.setObjectName("stat_label")
        bpm_unit.setAlignment(Qt.AlignCenter)
        bl.addWidget(bpm_title, alignment=Qt.AlignCenter)
        bl.addWidget(self._bpm_label)
        bl.addWidget(bpm_unit)
        layout.addWidget(bpm_card)

        stats_card = QFrame(); stats_card.setObjectName("card")
        sl = QVBoxLayout(stats_card); sl.setContentsMargins(14, 12, 14, 12); sl.setSpacing(8)
        self._stat_beats = self._stat_row(sl, "BEATS",        "0")
        self._stat_rate  = self._stat_row(sl, "SAMPLE RATE",  "-- Hz")
        self._stat_lost  = self._stat_row(sl, "PARSE ERRORS", "0")
        self._stat_ar    = self._stat_row(sl, "REJECTED",     "0")
        layout.addWidget(stats_card)

        subj_card = QFrame(); subj_card.setObjectName("card")
        subj_layout = QVBoxLayout(subj_card)
        subj_layout.setContentsMargins(14, 12, 14, 12); subj_layout.setSpacing(6)
        subj_hdr = QLabel("SUBJECT"); subj_hdr.setObjectName("stat_label")
        subj_layout.addWidget(subj_hdr)
        self._subj_lbl = QLabel("No subject loaded")
        self._subj_lbl.setStyleSheet(f"color:{TEXT_DIM};font-size:10px;")
        self._subj_lbl.setWordWrap(True)
        subj_layout.addWidget(self._subj_lbl)
        self._subj_cond_lbl = QLabel("")
        self._subj_cond_lbl.setStyleSheet(f"color:{AMBER};font-size:9px;")
        self._subj_cond_lbl.setWordWrap(True)
        subj_layout.addWidget(self._subj_cond_lbl)
        edit_subj_btn = QPushButton("SET SUBJECT")
        edit_subj_btn.clicked.connect(self._edit_subject)
        subj_layout.addWidget(edit_subj_btn)
        layout.addWidget(subj_card)

        conn_card = QFrame(); conn_card.setObjectName("card")
        cl = QVBoxLayout(conn_card); cl.setContentsMargins(14, 12, 14, 12); cl.setSpacing(6)
        port_lbl = QLabel("SERIAL PORT"); port_lbl.setObjectName("stat_label")
        self._port_combo = QComboBox()
        self._refresh_ports()
        ref_btn = QPushButton("↻  REFRESH")
        ref_btn.clicked.connect(self._refresh_ports)
        self._connect_btn = QPushButton("CONNECT")
        self._connect_btn.clicked.connect(self._on_connect)
        self._stop_btn = QPushButton("DISCONNECT")
        self._stop_btn.setObjectName("stop_btn")
        self._stop_btn.clicked.connect(self._on_disconnect)
        self._stop_btn.setEnabled(False)
        self._status_lbl = QLabel("IDLE")
        self._status_lbl.setObjectName("status_err")
        self._status_lbl.setAlignment(Qt.AlignCenter)
        for w in [port_lbl, self._port_combo, ref_btn,
                  self._connect_btn, self._stop_btn, self._status_lbl]:
            cl.addWidget(w)
        layout.addWidget(conn_card)

        rec_card = QFrame(); rec_card.setObjectName("card")
        rl2 = QVBoxLayout(rec_card); rl2.setContentsMargins(14, 12, 14, 12); rl2.setSpacing(6)
        rec_hdr = QLabel("RECORDING"); rec_hdr.setObjectName("stat_label")
        rl2.addWidget(rec_hdr)
        self._rec_btn = QPushButton("⏺  START RECORDING")
        self._rec_btn.setObjectName("rec_btn")
        self._rec_btn.clicked.connect(self._toggle_recording)
        self._rec_btn.setEnabled(False)
        rl2.addWidget(self._rec_btn)
        self._rec_time_lbl = QLabel("00:00")
        self._rec_time_lbl.setAlignment(Qt.AlignCenter)
        self._rec_time_lbl.setStyleSheet(
            f"color:{AMBER};font-size:18px;font-weight:bold;font-family:{FONT_MONO};")
        rl2.addWidget(self._rec_time_lbl)
        self._rec_info_lbl = QLabel("")
        self._rec_info_lbl.setStyleSheet(f"color:{TEXT_DIM};font-size:9px;")
        self._rec_info_lbl.setWordWrap(True)
        rl2.addWidget(self._rec_info_lbl)
        layout.addWidget(rec_card)

        cfg_card = QFrame(); cfg_card.setObjectName("card")
        cfg_l = QVBoxLayout(cfg_card); cfg_l.setContentsMargins(14, 12, 14, 12); cfg_l.setSpacing(6)
        cfg_hdr = QLabel("SETTINGS"); cfg_hdr.setObjectName("stat_label")
        cfg_l.addWidget(cfg_hdr)
        self._filter_cb = QCheckBox("BANDPASS 0.5–50 Hz")
        self._filter_cb.toggled.connect(self._on_filter_toggled)
        cfg_l.addWidget(self._filter_cb)
        self._notch_cb = QCheckBox("NOTCH 50 Hz (mains)")
        self._notch_cb.setEnabled(False)
        self._notch_cb.toggled.connect(self._on_notch_toggled)
        cfg_l.addWidget(self._notch_cb)
        self._artifact_cb = QCheckBox("ARTIFACT REJECTION")
        self._artifact_cb.toggled.connect(self._on_artifact_toggled)
        cfg_l.addWidget(self._artifact_cb)
        self._host_time_cb = QCheckBox("USE PC TIME AXIS")
        self._host_time_cb.toggled.connect(lambda c: self._set_host_time(c))
        cfg_l.addWidget(self._host_time_cb)
        clear_btn = QPushButton("CLEAR PLOTS")
        clear_btn.clicked.connect(self._clear_data)
        cfg_l.addWidget(clear_btn)
        layout.addWidget(cfg_card)

        layout.addStretch()
        scroll.setWidget(inner)
        return scroll

    def _stat_row(self, parent_layout, label: str, value: str) -> QLabel:
        row = QHBoxLayout()
        lbl = QLabel(label); lbl.setObjectName("stat_label")
        val = QLabel(value)
        val.setStyleSheet(f"color:{TEXT};font-size:12px;font-weight:bold;font-family:{FONT_MONO};")
        row.addWidget(lbl); row.addStretch(); row.addWidget(val)
        parent_layout.addLayout(row)
        return val

    def _connect_signals(self):
        self.refresh_files_button.clicked.connect(self._refresh_workspace_files)
        self.browse_button.clicked.connect(self._browse_csv)
        self.load_button.clicked.connect(self._load_selected_csv)
        self.preview_button.clicked.connect(self._refresh_preview)
        self.run_window_button.clicked.connect(self._run_window_analysis)
        self.run_full_button.clicked.connect(self._run_full_analysis)
        self.export_ml_button.clicked.connect(self._export_full_record_for_ml)
        self.batch_export_button.clicked.connect(self._batch_export_for_ml)
        self.batch_full_button.clicked.connect(self._batch_full_record_analysis)
        self.source_mode.currentIndexChanged.connect(self._update_source_controls)
        self.beat_source_combo.currentIndexChanged.connect(self._update_ppg_json_toggle)
        self.date_combo.currentIndexChanged.connect(self._on_date_changed)
        self.workspace_summary_view.anchorClicked.connect(self._on_summary_link_clicked)
        self._update_source_controls()
        self._update_ppg_json_toggle()

    def _log(self, message: str):
        self.log_text.appendPlainText(message)

    def _set_status(self, message: str):
        self.status_label.setText(message)
        self._log(message)

    def _update_source_controls(self):
        workspace_mode = self.source_mode.currentText() == "Workspace CSV"
        self.search_dir_edit.setEnabled(workspace_mode)
        self.refresh_files_button.setEnabled(workspace_mode)
        self.date_combo.setEnabled(workspace_mode)
        self.file_combo.setEnabled(workspace_mode)
        self.open_path_edit.setEnabled(not workspace_mode)
        self.browse_button.setEnabled(not workspace_mode)

    def _update_ppg_json_toggle(self):
        enabled = self.beat_source_combo.currentText() in ("Detect from PPG raw", "Detect from PPG (SWT-MSP)")
        self.save_ppg_json_check.setEnabled(enabled)

    def _refresh_workspace_files(self):
        search_dir = Path(self.search_dir_edit.text().strip() or DEFAULT_SEARCH_DIR)
        self.date_combo.clear()
        self.file_combo.clear()
        self.date_to_files = {}
        if not search_dir.exists() or not search_dir.is_dir():
            self._set_status("Workspace folder does not exist.")
            return
        candidates = sorted(search_dir.rglob("*.csv"))
        if not candidates:
            self._set_status("No CSV files found in workspace folder.")
            return

        for path in candidates:
            date_folder = path.parent.name
            if not date_folder or date_folder == search_dir.name:
                date_folder = "Root"
            if date_folder not in self.date_to_files:
                self.date_to_files[date_folder] = []
            self.date_to_files[date_folder].append(path)

        self.date_combo.blockSignals(True)
        for d in sorted(self.date_to_files.keys()):
            self.date_combo.addItem(d, d)
        self.date_combo.blockSignals(False)

        if self.date_combo.count() > 0:
            self.date_combo.setCurrentIndex(0)
            self._on_date_changed()

        self._set_status(f"Found {len(candidates)} CSV files across {len(self.date_to_files)} date folders.")
        self._update_workspace_summary(candidates)

    def _update_workspace_summary(self, csv_paths: list[Path]):
        subjects = {}
        total_time = 0.0
        total_recordings = len(csv_paths)

        all_ages = []
        male_count = 0
        female_count = 0
        conditions_count = {}

        for path in csv_paths:
            duration = _get_csv_duration(path)
            total_time += duration

            meta, _ = _read_metadata_for_csv(str(path))

            initials = "N/A"
            sex = "N/A"
            age = "N/A"
            conds = ["Normal"]

            if meta:
                initials = meta.get("patient_initials", "N/A").strip()
                sex = meta.get("sex", "N/A").strip()
                age_val = meta.get("age", None)
                if isinstance(age_val, (int, float)):
                    age = int(age_val)
                conds = meta.get("cardiac_conditions", ["Normal"])
                if not isinstance(conds, list):
                    conds = [str(conds)]

            if initials == "N/A" or not initials:
                stem_parts = path.stem.split("_")
                if stem_parts:
                    initials = stem_parts[0]

            initials = initials.upper()

            if initials not in subjects:
                subjects[initials] = {
                    "initials": initials,
                    "sex": sex,
                    "age": age,
                    "conditions": set(),
                    "recordings": [],
                    "total_duration": 0.0
                }

                if sex.lower() == "male":
                    male_count += 1
                elif sex.lower() == "female":
                    female_count += 1

                if isinstance(age, int):
                    all_ages.append(age)

            subjects[initials]["conditions"].update(conds)
            subjects[initials]["total_duration"] += duration
            subjects[initials]["recordings"].append({
                "path": str(path),
                "name": path.name,
                "date": path.parent.name,
                "duration": duration
            })

            for c in conds:
                conditions_count[c] = conditions_count.get(c, 0) + 1

        total_subjects = len(subjects)
        avg_age = sum(all_ages) / len(all_ages) if all_ages else 0.0
        min_age = min(all_ages) if all_ages else 0
        max_age = max(all_ages) if all_ages else 0

        total_hours = int(total_time // 3600)
        total_mins = int((total_time % 3600) // 60)
        total_secs = total_time % 60
        if total_hours > 0:
            total_time_str = f"{total_hours}h {total_mins}m {total_secs:.1f}s"
        elif total_mins > 0:
            total_time_str = f"{total_mins}m {total_secs:.1f}s"
        else:
            total_time_str = f"{total_secs:.1f} seconds"

        conds_list = []
        for cond, count in sorted(conditions_count.items(), key=lambda x: x[1], reverse=True):
            conds_list.append(f"{cond}: {count}")
        conditions_breakdown = ", ".join(conds_list) if conds_list else "None"

        subjects_rows = ""
        for initials, sub in sorted(subjects.items()):
            cond_badges = ""
            for c in sorted(sub["conditions"]):
                style = "background-color: #c6f6d5; color: #22543d;" if c.lower() == "normal" else "background-color: #fed7d7; color: #9b2c2c;"
                cond_badges += f'<span style="border-radius: 4px; padding: 2px 6px; font-size: 10px; font-weight: bold; margin-right: 4px; {style}">{c}</span>'

            demo_str = f"{sub['sex']}, {sub['age']} yrs" if sub['sex'] != "N/A" and sub['age'] != "N/A" else "Unknown Demographics"

            rec_links = ""
            for r in sorted(sub["recordings"], key=lambda x: (x["date"], x["name"])):
                rec_links += f"""
                <a href="load:{r['path']}" style="text-decoration: none; display: inline-block; background-color: #ffffff; border: 1px solid #cbd5e0; border-radius: 4px; padding: 3px 8px; font-size: 11px; color: #2b6cb0; font-weight: 600; margin-right: 6px; margin-bottom: 4px; box-shadow: 0 1px 2px rgba(0,0,0,0.05);">
                    📁 {r['date']}/{r['name']} ({r['duration']:.1f}s)
                </a>
                """

            subjects_rows += f"""
            <tr style="border-bottom: 1px solid #edf2f7;">
                <td style="padding: 10px; font-weight: bold; color: #1a365d; font-size: 13px;">👤 {initials}</td>
                <td style="padding: 10px; color: #4a5568;">{demo_str}</td>
                <td style="padding: 10px;">{cond_badges}</td>
                <td style="padding: 10px; text-align: center; font-weight: bold; color: #2d3748;">{len(sub['recordings'])}</td>
                <td style="padding: 10px; text-align: right; font-weight: bold; color: #dd6b20;">{sub['total_duration']:.1f} s</td>
            </tr>
            <tr style="background-color: #f7fafc; border-bottom: 1px solid #edf2f7;">
                <td colspan="5" style="padding: 8px 16px;">
                    <div style="font-size: 10px; color: #718096; margin-bottom: 5px; font-weight: 600;">Load Recording:</div>
                    <div style="line-height: 1.6;">
                        {rec_links}
                    </div>
                </td>
            </tr>
            """

        html = f"""
        <html>
        <body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background-color: #f8f9fa; color: #2d3748; padding: 10px; margin: 0;">
            <div style="font-size: 17px; font-weight: bold; color: #1a365d; border-bottom: 2px solid #2b6cb0; padding-bottom: 6px; margin-bottom: 12px;">📊 Workspace Overview Dashboard</div>

            <!-- Stats Breakdown Cards Grid -->
            <table style="width: 100%; border-collapse: separate; border-spacing: 10px; margin-bottom: 15px;">
                <tr>
                    <!-- Demographic Summary Card -->
                    <td style="width: 50%; vertical-align: top; background-color: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; box-shadow: 0 2px 4px rgba(0,0,0,0.05);">
                        <div style="font-weight: bold; color: #2b6cb0; margin-bottom: 8px; font-size: 13px;">👥 Demographic Summary</div>
                        <table style="width: 100%; border-collapse: collapse; font-size: 12px;">
                            <tr>
                                <td style="padding: 5px 0; border-bottom: 1px solid #edf2f7; color: #4a5568;">Total Unique Subjects</td>
                                <td style="padding: 5px 0; border-bottom: 1px solid #edf2f7; text-align: right; font-weight: bold; color: #1a202c;">{total_subjects}</td>
                            </tr>
                            <tr>
                                <td style="padding: 5px 0; border-bottom: 1px solid #edf2f7; color: #4a5568;">Gender Breakdown</td>
                                <td style="padding: 5px 0; border-bottom: 1px solid #edf2f7; text-align: right; font-weight: 500;">Male: <span style="color: #2b6cb0; font-weight: bold;">{male_count}</span> | Female: <span style="color: #b83280; font-weight: bold;">{female_count}</span></td>
                            </tr>
                            <tr>
                                <td style="padding: 5px 0; color: #4a5568;">Age Distribution</td>
                                <td style="padding: 5px 0; text-align: right; font-weight: 500;">Avg: <span style="color: #2d3748; font-weight: bold;">{avg_age:.1f}</span> yrs (Range: {min_age} - {max_age})</td>
                            </tr>
                        </table>
                    </td>

                    <!-- Conditions & Records Summary Card -->
                    <td style="width: 50%; vertical-align: top; background-color: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; box-shadow: 0 2px 4px rgba(0,0,0,0.05);">
                        <div style="font-weight: bold; color: #2b6cb0; margin-bottom: 8px; font-size: 13px;">📁 Clinical & Recording Stats</div>
                        <table style="width: 100%; border-collapse: collapse; font-size: 12px;">
                            <tr>
                                <td style="padding: 5px 0; border-bottom: 1px solid #edf2f7; color: #4a5568;">Total Recordings</td>
                                <td style="padding: 5px 0; border-bottom: 1px solid #edf2f7; text-align: right; font-weight: bold; color: #1a202c;">{total_recordings}</td>
                            </tr>
                            <tr>
                                <td style="padding: 5px 0; border-bottom: 1px solid #edf2f7; color: #4a5568;">Total Cumulative Time</td>
                                <td style="padding: 5px 0; border-bottom: 1px solid #edf2f7; text-align: right; font-weight: bold; color: #dd6b20;">{total_time_str}</td>
                            </tr>
                            <tr>
                                <td style="padding: 5px 0; color: #4a5568;">Cardiac Conditions</td>
                                <td style="padding: 5px 0; text-align: right; font-size: 11px; font-weight: 600; color: #2d3748;">{conditions_breakdown}</td>
                            </tr>
                        </table>
                    </td>
                </tr>
            </table>

            <!-- Subjects List Table -->
            <div style="font-weight: bold; color: #1a365d; margin-bottom: 8px; font-size: 14px; border-bottom: 1px solid #cbd5e0; padding-bottom: 4px;">📂 Subject Recordings Directory</div>
            <table style="width: 100%; border-collapse: collapse; background-color: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px;">
                <thead>
                    <tr style="background-color: #ebf8ff; color: #2b6cb0; text-align: left; border-bottom: 2px solid #bee3f8; font-size: 12px;">
                        <th style="padding: 10px;">Subject</th>
                        <th style="padding: 10px;">Demographics</th>
                        <th style="padding: 10px;">Conditions</th>
                        <th style="padding: 10px; text-align: center;">Recordings</th>
                        <th style="padding: 10px; text-align: right;">Total Duration</th>
                    </tr>
                </thead>
                <tbody>
                    {subjects_rows}
                </tbody>
            </table>
        </body>
        </html>
        """
        self.workspace_summary_view.setHtml(html)

    def _on_date_changed(self):
        self.file_combo.clear()
        selected_date = self.date_combo.currentText()
        if not selected_date or not hasattr(self, "date_to_files") or selected_date not in self.date_to_files:
            return
        files = self.date_to_files[selected_date]
        for path in sorted(files, key=lambda p: p.name):
            self.file_combo.addItem(path.name, str(path))

    def _on_summary_link_clicked(self, url):
        path_str = url.toString()
        if path_str.startswith("load:"):
            csv_path = path_str[5:]
            self._load_recording_by_path(csv_path)

    def _load_recording_by_path(self, csv_path: str):
        path_obj = Path(csv_path)
        if not path_obj.exists():
            QMessageBox.warning(self, "File Not Found", f"The CSV file does not exist:\n{csv_path}")
            return

        self.source_mode.setCurrentText("Workspace CSV")
        self._update_source_controls()

        date_folder = path_obj.parent.name
        search_dir = Path(self.search_dir_edit.text().strip() or DEFAULT_SEARCH_DIR)
        if not date_folder or date_folder == search_dir.name:
            date_folder = "Root"

        index_date = self.date_combo.findText(date_folder)
        if index_date >= 0:
            self.date_combo.blockSignals(True)
            self.date_combo.setCurrentIndex(index_date)
            self.date_combo.blockSignals(False)
            self._on_date_changed()

        index_file = self.file_combo.findData(str(path_obj))
        if index_file < 0:
            index_file = self.file_combo.findText(path_obj.name)

        if index_file >= 0:
            self.file_combo.setCurrentIndex(index_file)

        self._load_selected_csv()

    def _browse_csv(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Open CSV", str(Path.cwd()), "CSV Files (*.csv)")
        if file_path:
            self.open_path_edit.setText(file_path)

    def _selected_csv_path(self):
        if self.source_mode.currentText() == "Workspace CSV":
            if self.file_combo.count() == 0:
                return ""
            return self.file_combo.currentData() or self.file_combo.currentText()
        return self.open_path_edit.text().strip()

    def _load_selected_csv(self):
        csv_path = self._selected_csv_path()
        if not csv_path:
            QMessageBox.information(self, "Select CSV", "Choose a CSV file first.")
            return
        if not Path(csv_path).exists():
            QMessageBox.warning(self, "Missing file", f"CSV file not found:\n{csv_path}")
            return

        try:
            raw_df = _read_csv_from_source(None, csv_path)
            df = _prepare_df(raw_df)
        except Exception as exc:
            QMessageBox.critical(self, "Load failed", f"Failed to load CSV:\n{exc}")
            return

        self.raw_df = raw_df
        self.df = df
        self.current_csv_path = csv_path
        self.file_label = Path(csv_path).stem
        self.full_result = None
        if hasattr(self, "export_ml_button"):
            self.export_ml_button.setEnabled(False)
            self.export_ml_status.setText("")
        if hasattr(self, "batch_export_status"):
            self.batch_export_status.setText("")

        try:
            self.meta_data, self.meta_path_display = _read_metadata_for_csv(csv_path)
        except Exception as exc:
            self.meta_data = None
            self.meta_path_display = ""
            self._log(f"Metadata read failed: {exc}")

        self.scg_df = df[df[["x_g", "y_g", "z_g"]].notna().any(axis=1)].copy()
        self.beats_df = df[df["beat_event"] == 1].copy()
        self.ppg_df = df[df[OPTIONAL_PPG_COL].notna()].copy() if OPTIONAL_PPG_COL in df.columns else pd.DataFrame()
        if self.scg_df.empty:
            QMessageBox.warning(self, "No SCG data", "No SCG rows found (x_g/y_g/z_g are empty for all rows).")
            return

        self.duration_s, self.actual_hz = _compute_rate(self.scg_df)
        self.fs_infer = self.override_hz_spin.value() if self.override_fs_check.isChecked() else self.actual_hz
        if self.fs_infer <= 0:
            QMessageBox.warning(self, "Invalid rate", "Invalid sampling rate inferred. Check timestamp_ms.")
            return

        self.t0_ms = float(self.scg_df["timestamp_ms"].iloc[0])
        self.scg_df["time_s"] = (self.scg_df["timestamp_ms"] - self.t0_ms) / 1000.0
        self.beats_df["time_s"] = (self.beats_df["timestamp_ms"] - self.t0_ms) / 1000.0 if not self.beats_df.empty else np.array([])
        if not self.ppg_df.empty:
            self.ppg_df["time_s"] = (self.ppg_df["timestamp_ms"] - self.t0_ms) / 1000.0

        self.max_t = float(self.scg_df["time_s"].iloc[-1])
        self.trim_end_spin.setMaximum(max(self.max_t, 0.0))
        self.trim_end_spin.setValue(self.max_t)
        self.window_start_spin.setMaximum(max(self.max_t, 0.0))
        self.window_size_spin.setMaximum(max(0.5, self.max_t))
        self.window_size_spin.setValue(min(10.0, max(0.5, self.max_t)))
        self.trim_start_spin.setMaximum(max(self.max_t, 0.0))

        self.metric_samples.setText(f"SCG Samples: {len(self.scg_df):,}")
        self.metric_beats.setText(f"PPG Beats: {len(self.beats_df):,}")
        self.metric_rate.setText(f"Actual Rate: {self.actual_hz:.2f} Hz")
        diff_hz = self.actual_hz - self.expected_hz_spin.value()
        pct = (diff_hz / self.expected_hz_spin.value() * 100.0) if self.expected_hz_spin.value() > 0 else 0.0
        self.metric_error.setText(f"Rate Error: {diff_hz:+.2f} Hz ({pct:+.2f}%)")

        self.metadata_text.setHtml(_generate_metadata_html(self.meta_data, self.duration_s))

        self._refresh_preview()
        self._set_status(f"Loaded {Path(csv_path).name}")

    def _base_params(self):
        return {
            "beat_source": self.beat_source_combo.currentText(),
            "ppg_bp_low": self.ppg_bp_low_spin.value(),
            "ppg_bp_high": self.ppg_bp_high_spin.value(),
            "ppg_max_bpm": self.ppg_max_bpm_spin.value(),
            "ppg_prom": self.ppg_prom_spin.value(),
            "fs_proc": float(self.target_fs_spin.value()),
            "shift_ppg_align": self.shift_ppg_check.isChecked(),
        }

    def _build_processing_state(self):
        if self.scg_df.empty:
            return None
        self.scg_raw = self.scg_df["z_g"].to_numpy(dtype=float)
        self.scg_proc_full, self.fs_proc = _processing_signal(
            self.scg_raw,
            self.fs_infer,
            float(self.target_fs_spin.value()),
            self.preprocessing_mode.currentText(),
        )
        self.beat_times_s = self.beats_df["time_s"].to_numpy(dtype=float) if len(self.beats_df) > 0 else np.array([], dtype=float)
        self.ppg_info = _current_ppg_info(
            self.ppg_df,
            self.beat_times_s,
            self.beat_source_combo.currentText(),
            self.ppg_bp_low_spin.value(),
            self.ppg_bp_high_spin.value(),
            self.ppg_max_bpm_spin.value(),
            self.ppg_prom_spin.value(),
            self.fs_proc,
        )
        return self.ppg_info

    def _refresh_preview(self):
        if self.scg_df.empty:
            return
        self._build_processing_state()
        self._plot_ppg_preview()

    def _plot_ppg_preview(self):
        ppg_vis_filtered = self.ppg_info.get("ppg_vis_filtered")
        if ppg_vis_filtered is None or len(ppg_vis_filtered) == 0:
            ax = self.ppg_preview_plot.canvas.clear_and_get_axes()
            ax.text(0.5, 0.5, "No PPG data available", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
            self.ppg_preview_plot.draw()
            return
        ppg_time_s = self.ppg_info.get("ppg_time_s", np.array([]))
        ax = self.ppg_preview_plot.canvas.clear_and_get_axes()
        ax.plot(ppg_time_s, ppg_vis_filtered, color="#ff4757", linewidth=1.0)
        ax.set_title("Processed PPG and Detected Peaks")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("PPG")
        ax.grid(True, alpha=0.25)
        beat_source = self.beat_source_combo.currentText()
        if beat_source in ("Detect from PPG raw", "Detect from PPG (SWT-MSP)"):
            plot_peaks_idx = self.ppg_info.get("ppg_vis_peaks_idx", np.array([], dtype=int))
        else:
            plot_peaks_idx = _map_times_to_indices(ppg_time_s, self.beat_times_s)
        if len(plot_peaks_idx) > 0:
            ax.scatter(ppg_time_s[plot_peaks_idx], ppg_vis_filtered[plot_peaks_idx], s=22, color="#00e5ff", edgecolors="none")
        self.ppg_preview_plot.draw()

    def _start_worker(self, mode: str, inputs: dict):
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.information(self, "Busy", "Analysis is already running.")
            return
        self.worker = AnalysisWorker(mode, inputs)
        self.worker.progress.connect(self.progress_bar.setValue)
        self.worker.status.connect(self._set_status)
        self.worker.failed.connect(self._worker_failed)
        self.worker.finished_result.connect(self._worker_finished)
        self.progress_bar.setValue(0)
        self.worker.start()

    def _worker_failed(self, traceback_text: str):
        self.progress_bar.setValue(0)
        self.status_label.setText("Analysis failed")
        self._log(traceback_text)
        QMessageBox.critical(self, "Analysis failed", traceback_text)

    def _worker_finished(self, result: dict):
        self.progress_bar.setValue(100)
        if result.get("warning"):
            self.status_label.setText(result["warning"])
            QMessageBox.warning(self, "Analysis warning", result["warning"])
            return
        if self.worker.mode == "window":
            self.window_result = result
            self._render_window_result(result)
            self.tabs.setCurrentWidget(self.window_tab)
            self.status_label.setText("Window analysis complete")
            return
        self.full_result = result
        self._render_full_result(result)
        self.tabs.setCurrentWidget(self.full_tab)
        self.export_ml_button.setEnabled(True)
        self.export_ml_status.setText("Ready to export")
        for message in result.get("save_messages", []):
            self._log(message)
            QMessageBox.information(self, "Saved", message)
        self.status_label.setText("Full record analysis complete")

    def _window_inputs(self):
        if self.scg_df.empty or len(self.scg_proc_full) == 0:
            return None
        return {
            **self._base_params(),
            "scg_proc_full": self.scg_proc_full,
            "scg_raw": self.scg_raw,
            "fs_infer": self.fs_infer,
            "start_time": self.window_start_spin.value(),
            "window_size": self.window_size_spin.value(),
            "svmd_alpha": self.svmd_alpha_spin.value(),
            "prominence_factor": self.prominence_spin.value(),
            "power_exp": self.power_spin.value(),
            "beat_times_s": self.ppg_info.get("beat_times_s", np.array([], dtype=float)),
            "ppg_peaks_ref": self.ppg_info.get("ppg_peaks_ref", np.array([], dtype=int)),
            "ppg_peaks_full": self.ppg_info.get("ppg_peaks_full", np.array([], dtype=int)),
            "ref_fs": self.ppg_info.get("ref_fs", 100.0),
            "use_iqr_filter": self.use_iqr_filter_check.isChecked(),
            "save_json_output": self.save_json_check.isChecked(),
            "output_folder": self.output_folder_edit.text().strip() or "Saved_Peaks",
            "file_label": self.file_label,
        }

    def _full_inputs(self):
        if self.scg_df.empty or len(self.scg_proc_full) == 0:
            return None
        trim_start = self.trim_start_spin.value()
        trim_end = self.trim_end_spin.value()
        if trim_start >= trim_end:
            QMessageBox.warning(self, "Invalid trim range", "Trim start must be strictly less than trim end.")
            return None
        return {
            **self._base_params(),
            "scg_proc_full": self.scg_proc_full,
            "scg_raw": self.scg_raw,
            "fs_proc": self.fs_proc,
            "fs_infer": self.fs_infer,
            "trim_start": trim_start,
            "trim_end": trim_end,
            "beat_times_s": self.ppg_info.get("beat_times_s", np.array([], dtype=float)),
            "ppg_peaks_ref": self.ppg_info.get("ppg_peaks_ref", np.array([], dtype=int)),
            "ppg_peaks_full": self.ppg_info.get("ppg_peaks_full", np.array([], dtype=int)),
            "ppg_peak_times_s": self.ppg_info.get("ppg_peak_times_s", np.array([], dtype=float)),
            "ref_fs": self.ppg_info.get("ref_fs", 100.0),
            "show_sqa_overlay": self.show_sqa_overlay.isChecked(),
            "sqa_segment_seconds": self.sqa_segment_spin.value(),
            "min_flags_to_reject": self.min_flags_spin.value(),
            "kurt_thresh": self.kurt_thresh_spin.value(),
            "zcr_low": self.zcr_low_spin.value(),
            "zcr_high": self.zcr_high_spin.value(),
            "env_thresh": self.env_thresh_spin.value(),
            "rms_low_percentile": self.rms_low_percentile_spin.value(),
            "rms_high_percentile": self.rms_high_percentile_spin.value(),
            "rms_low_mad_mult": self.rms_low_mad_spin.value(),
            "rms_high_mad_mult": self.rms_high_mad_spin.value(),
            "exclude_bad_windows": self.exclude_bad_windows_check.isChecked(),
            "bad_window_fraction_threshold": self.bad_window_fraction_spin.value(),
            "use_iqr_filter": self.use_iqr_filter_check.isChecked(),
            "svmd_alpha": self.svmd_alpha_spin.value(),
            "prominence_factor": self.prominence_spin.value(),
            "power_exp": self.power_spin.value(),
            "save_json_output": self.save_json_check.isChecked(),
            "save_ppg_json_output": self.save_ppg_json_check.isChecked(),
            "output_folder": self.output_folder_edit.text().strip() or "Saved_Peaks",
            "beat_source": self.beat_source_combo.currentText(),
            "file_label": self.file_label,
        }

    def _run_window_analysis(self):
        if self.scg_df.empty:
            QMessageBox.information(self, "No data", "Load a CSV first.")
            return
        self._build_processing_state()
        inputs = self._window_inputs()
        if inputs is None:
            return
        self._set_status("Running window analysis...")
        self._start_worker("window", inputs)

    def _run_full_analysis(self):
        if self.scg_df.empty:
            QMessageBox.information(self, "No data", "Load a CSV first.")
            return
        self._build_processing_state()
        inputs = self._full_inputs()
        if inputs is None:
            return
        self._set_status("Running full record analysis...")
        self._start_worker("full", inputs)

    def _build_export_defaults(self) -> dict:
        defaults = {}
        meta = self.meta_data or {}
        if meta:
            defaults.update({
                "patient_initials": meta.get("patient_initials", ""),
                "age": meta.get("age"),
                "sex": meta.get("sex"),
                "weight_kg": meta.get("weight_kg"),
                "height_cm": meta.get("height_cm"),
                "bmi": meta.get("bmi"),
                "cardiac_conditions": meta.get("cardiac_conditions", []),
                "notes": meta.get("notes", ""),
                "session_start": meta.get("session_start"),
                "sample_rate_ppg_hz": meta.get("sample_rate_ppg_hz", PPG_SAMPLE_RATE),
                "filter_enabled": meta.get("filter_enabled"),
                "notch_50hz_enabled": meta.get("notch_50hz_enabled"),
            })

        if not defaults and self._subject:
            defaults.update({
                "patient_initials": self._subject.get("initials", ""),
                "age": self._subject.get("age"),
                "sex": self._subject.get("sex"),
                "weight_kg": self._subject.get("weight_kg"),
                "height_cm": self._subject.get("height_cm"),
                "bmi": self._subject.get("bmi"),
                "cardiac_conditions": self._subject.get("conditions", []),
                "notes": self._subject.get("notes", ""),
                "sample_rate_ppg_hz": PPG_SAMPLE_RATE,
            })

        if not defaults.get("patient_initials") and self.file_label:
            defaults["patient_initials"] = self.file_label.split("_")[0]

        return defaults

    def _export_full_record_for_ml(self):
        if self.scg_df.empty:
            QMessageBox.information(self, "No data", "Load a CSV first.")
            return
        if self.full_result is None:
            QMessageBox.information(self, "No analysis", "Run full record analysis before exporting.")
            return

        trim_start = self.trim_start_spin.value()
        trim_end = self.trim_end_spin.value()
        scg_df = self.scg_df.copy()
        if "time_s" not in scg_df.columns:
            t0 = float(scg_df["timestamp_ms"].iloc[0])
            scg_df["time_s"] = (scg_df["timestamp_ms"] - t0) / 1000.0

        if trim_end > trim_start:
            scg_df = scg_df[(scg_df["time_s"] >= trim_start) & (scg_df["time_s"] <= trim_end)].copy()

        if scg_df.empty:
            QMessageBox.warning(self, "No data", "Trim range contains no SCG samples.")
            return

        defaults = self._build_export_defaults()
        dlg = ExportMlDialog(self, patient_id=self.file_label, existing=defaults)
        if dlg.exec_() != QDialog.Accepted:
            return

        meta_fields = dlg.get_metadata()
        meta_fields["patient_id"] = self.file_label
        meta_fields["session_start"] = defaults.get("session_start") or datetime.now().isoformat()
        meta_fields["sample_rate_ppg_hz"] = defaults.get("sample_rate_ppg_hz", PPG_SAMPLE_RATE)
        meta_fields["filter_enabled"] = defaults.get("filter_enabled")
        meta_fields["notch_50hz_enabled"] = defaults.get("notch_50hz_enabled")

        ao_peaks = self.full_result.get("all_ao_peaks", np.array([], dtype=int))
        ppg_peak_times_s = None
        ppg_raw_series = None
        ppg_fs = None
        ref_fs = float(self.ppg_info.get("ref_fs", 0.0))
        ppg_peaks_ref_trim = self.full_result.get("ppg_peaks_ref_trim", np.array([], dtype=int))
        if ref_fs > 0 and len(ppg_peaks_ref_trim) > 0:
            ppg_times = ppg_peaks_ref_trim.astype(float) / ref_fs
            ppg_times = ppg_times - float(trim_start)
            ppg_peak_times_s = ppg_times[ppg_times >= 0.0]

        if not self.ppg_df.empty:
            ppg_df = self.ppg_df.copy()
            if "time_s" not in ppg_df.columns:
                ppg_df["time_s"] = (ppg_df["timestamp_ms"] - float(ppg_df["timestamp_ms"].iloc[0])) / 1000.0
            if trim_end > trim_start:
                ppg_df = ppg_df[(ppg_df["time_s"] >= trim_start) & (ppg_df["time_s"] <= trim_end)].copy()
            if not ppg_df.empty:
                ppg_raw_series = ppg_df[OPTIONAL_PPG_COL].to_numpy(dtype=float)
                _, ppg_fs = _compute_rate_from_ts(ppg_df["timestamp_ms"].to_numpy(dtype=float))

        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_base = os.path.join(script_dir, ML_EXPORT_DIR)
        try:
            exported = export_subject_for_ml(
                scg_df,
                meta_fields,
                ao_peaks,
                self.fs_proc,
                output_base,
                ppg_peak_times_s=ppg_peak_times_s,
                ppg_raw=ppg_raw_series,
                ppg_fs=ppg_fs,
                ppg_key="PPG_Peaks",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))
            return

        rel_csv = os.path.relpath(exported["csv_path"], script_dir)
        self.export_ml_status.setText(f"Exported: {rel_csv}")
        if hasattr(self, "batch_export_status"):
            self.batch_export_status.setText("")
        QMessageBox.information(
            self,
            "Export complete",
            f"Exported CSV:\n{exported['csv_path']}\n\nMeta JSON:\n{exported['meta_path']}"
        )

    def _batch_export_for_ml(self):
        search_dir = Path(self.search_dir_edit.text().strip() or DEFAULT_SEARCH_DIR)
        if not search_dir.exists() or not search_dir.is_dir():
            QMessageBox.warning(self, "Missing folder", "Workspace folder does not exist.")
            return

        min_duration = float(self.batch_min_seconds_spin.value())
        candidates = sorted(search_dir.rglob("*.csv"))
        if not candidates:
            QMessageBox.information(self, "No files", "No CSV files found for batch export.")
            return

        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_base = os.path.join(script_dir, ML_EXPORT_DIR)

        exported_paths = []
        skipped_paths = []
        failed_paths = []

        def _load_peaks_seconds(json_path: str, key_hint: str) -> np.ndarray:
            if not os.path.exists(json_path):
                return np.array([], dtype=float)
            with open(json_path, "r", encoding="utf-8") as handle:
                payload = json.load(handle) or {}
            times = payload.get(key_hint)
            if times is None and payload:
                times = next(iter(payload.values()))
            if not times:
                return np.array([], dtype=float)
            return np.asarray([parse_timestamp_to_seconds(t) for t in times], dtype=float)

        for path in candidates:
            duration_s = _get_csv_duration(path)
            if duration_s < min_duration:
                skipped_paths.append(path)
                continue

            try:
                raw_df = _read_csv_from_source(None, str(path))
                df = _prepare_df(raw_df)
            except Exception as exc:
                failed_paths.append((path, str(exc)))
                continue

            scg_df = df[df[["x_g", "y_g", "z_g"]].notna().any(axis=1)].copy()
            if scg_df.empty:
                failed_paths.append((path, "No SCG samples found"))
                continue

            ppg_df = df[df[OPTIONAL_PPG_COL].notna()].copy() if OPTIONAL_PPG_COL in df.columns else pd.DataFrame()
            scg_start_ts = float(scg_df["timestamp_ms"].iloc[0])
            scg_end_ts = float(scg_df["timestamp_ms"].iloc[-1])
            if not ppg_df.empty:
                ppg_df = ppg_df[(ppg_df["timestamp_ms"] >= scg_start_ts) & (ppg_df["timestamp_ms"] <= scg_end_ts)].copy()

            meta, _ = _read_metadata_for_csv(str(path))
            meta = meta or {}

            patient_id = path.stem
            meta_fields = {
                "patient_id": patient_id,
                "patient_initials": meta.get("patient_initials") or patient_id.split("_")[0],
                "age": meta.get("age"),
                "sex": meta.get("sex"),
                "weight_kg": meta.get("weight_kg"),
                "height_cm": meta.get("height_cm"),
                "bmi": meta.get("bmi"),
                "cardiac_conditions": meta.get("cardiac_conditions") or ["Normal"],
                "notes": meta.get("notes", ""),
                "session_start": meta.get("session_start") or datetime.now().isoformat(),
                "sample_rate_ppg_hz": meta.get("sample_rate_ppg_hz", PPG_SAMPLE_RATE),
                "filter_enabled": meta.get("filter_enabled"),
                "notch_50hz_enabled": meta.get("notch_50hz_enabled"),
            }

            fs_hint = meta.get("sample_rate_scg_hz") or 0
            if not fs_hint:
                _, inferred_fs = _compute_rate_from_ts(scg_df["timestamp_ms"].to_numpy(dtype=float))
                fs_hint = inferred_fs if inferred_fs > 0 else ML_TARGET_FS

            ppg_peak_times_s = np.array([], dtype=float)
            ppg_raw_series = None
            ppg_fs = None
            if not ppg_df.empty:
                ppg_info = _current_ppg_info(
                    ppg_df,
                    beat_times_s=np.array([], dtype=float),
                    beat_source=self.beat_source_combo.currentText(),
                    ppg_bp_low=self.ppg_bp_low_spin.value(),
                    ppg_bp_high=self.ppg_bp_high_spin.value(),
                    ppg_max_bpm=self.ppg_max_bpm_spin.value(),
                    ppg_prom=self.ppg_prom_spin.value(),
                    fs_proc=float(fs_hint),
                )
                ppg_peak_times_s = ppg_info.get("ppg_peak_times_s", np.array([], dtype=float))
                ppg_ts0 = float(ppg_df["timestamp_ms"].iloc[0])
                offset_s = (ppg_ts0 - scg_start_ts) / 1000.0
                if ppg_peak_times_s.size > 0:
                    ppg_peak_times_s = ppg_peak_times_s + offset_s

                ppg_raw_series = ppg_df[OPTIONAL_PPG_COL].to_numpy(dtype=float)
                _, ppg_fs = _compute_rate_from_ts(ppg_df["timestamp_ms"].to_numpy(dtype=float))

                ao_json_path = os.path.join("Saved_Peaks", f"{patient_id}_AO_Peaks.json")
                ao_key = f"{patient_id}_AO_Peaks"
                ao_seconds = _load_peaks_seconds(ao_json_path, ao_key)
                if ao_seconds.size > 1 and ppg_peak_times_s.size > 1:
                    ao_idx = np.round(ao_seconds * float(fs_hint)).astype(int)
                    ref_fs = float(ppg_info.get("ref_fs", 0.0))
                    ppg_idx = np.round(ppg_peak_times_s * ref_fs).astype(int) if ref_fs > 0 else np.array([], dtype=int)
                    if ppg_idx.size > 1 and ref_fs > 0:
                        ptt_seconds, _seg = _calculate_high_corr_ptt(ao_idx, ppg_idx, float(fs_hint), ref_fs)
                        if ptt_seconds > 0:
                            ppg_peak_times_s = ppg_peak_times_s - float(ptt_seconds)
                            ppg_peak_times_s = ppg_peak_times_s[ppg_peak_times_s >= 0.0]

            try:
                exported = export_subject_for_ml(
                    scg_df,
                    meta_fields,
                    np.array([], dtype=int),
                    fs_hint,
                    output_base,
                    ppg_peak_times_s=ppg_peak_times_s,
                    ppg_raw=ppg_raw_series,
                    ppg_fs=ppg_fs,
                    ppg_key="PPG_Peaks",
                )
                exported_paths.append(exported["csv_path"])
            except Exception as exc:
                failed_paths.append((path, str(exc)))

        if hasattr(self, "batch_export_status"):
            self.batch_export_status.setText(f"Batch exported: {len(exported_paths)}")
        self.export_ml_status.setText("")

        summary = (
            f"Exported: {len(exported_paths)}\n"
            f"Skipped (duration < {min_duration:.1f}s): {len(skipped_paths)}\n"
            f"Failed: {len(failed_paths)}"
        )
        QMessageBox.information(self, "Batch export complete", summary)

    def _render_batch_recap(self, recap_rows: list[dict], summary: dict) -> None:
        if not hasattr(self, "batch_recap_view"):
            return

        if not recap_rows:
            self.batch_recap_view.setHtml(
                f"<b>No batch recap generated.</b><br>{summary.get('message', '')}"
            )
            return

        header_cells = "".join(
            f"<th style='padding:6px;border-bottom:1px solid #e2e8f0;text-align:left;'>{h}</th>"
            for h in summary.get("headers", [])
        )
        body_rows = ""
        for row in recap_rows:
            cells = "".join(
                f"<td style='padding:6px;border-bottom:1px solid #edf2f7;'>{row.get(h, '')}</td>"
                for h in summary.get("headers", [])
            )
            body_rows += f"<tr>{cells}</tr>"

        skipped = summary.get("skipped", 0)
        failed = summary.get("failed", 0)
        min_duration = summary.get("min_duration", 0.0)
        csv_path = summary.get("csv_path", "")
        csv_line = f"Recap CSV: {csv_path}" if csv_path else "Recap CSV: not saved"

        failed_list = ""
        if summary.get("failed_details"):
            failed_items = "".join(
                f"<li>{item}</li>" for item in summary["failed_details"]
            )
            failed_list = f"<div style='margin-top:6px;'><b>Failed:</b><ul>{failed_items}</ul></div>"

        html = f"""
        <html>
        <body style="font-family:-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; font-size:12px;">
            <div style="margin-bottom:8px;">
                <b>Batch Full Analysis Recap</b><br>
                Processed: {len(recap_rows)} | Skipped (< {min_duration:.1f}s): {skipped} | Failed: {failed}<br>
                {csv_line}
            </div>
            <table style="border-collapse:collapse;width:100%;">
                <thead><tr>{header_cells}</tr></thead>
                <tbody>{body_rows}</tbody>
            </table>
            {failed_list}
        </body>
        </html>
        """
        self.batch_recap_view.setHtml(html)

    def _batch_full_record_analysis(self):
        search_dir = Path(self.search_dir_edit.text().strip() or DEFAULT_SEARCH_DIR)
        if not search_dir.exists() or not search_dir.is_dir():
            QMessageBox.warning(self, "Missing folder", "Workspace folder does not exist.")
            return

        def _metric_value(val, digits=4):
            if val is None:
                return "N/A"
            try:
                if np.isfinite(val):
                    return round(float(val), digits)
            except Exception:
                return "N/A"
            return "N/A"

        min_duration = float(self.batch_min_seconds_spin.value())
        candidates = sorted(search_dir.rglob("*.csv"))
        if not candidates:
            QMessageBox.information(self, "No files", "No CSV files found for batch analysis.")
            return

        recap_rows = []
        skipped_paths = []
        failed_paths = []

        script_dir = os.path.dirname(os.path.abspath(__file__))
        out_dir = os.path.join(script_dir, "Batch_Reports")

        for path in candidates:
            duration_s = _get_csv_duration(path)
            if duration_s < min_duration:
                skipped_paths.append(path)
                continue

            try:
                raw_df = _read_csv_from_source(None, str(path))
                df = _prepare_df(raw_df)
            except Exception as exc:
                failed_paths.append((path, str(exc)))
                continue

            scg_df = df[df[["x_g", "y_g", "z_g"]].notna().any(axis=1)].copy()
            if scg_df.empty:
                failed_paths.append((path, "No SCG samples found"))
                continue

            beats_df = df[df["beat_event"] == 1].copy()
            ppg_df = df[df[OPTIONAL_PPG_COL].notna()].copy() if OPTIONAL_PPG_COL in df.columns else pd.DataFrame()

            t0 = float(scg_df["timestamp_ms"].iloc[0])
            scg_df["time_s"] = (scg_df["timestamp_ms"] - t0) / 1000.0
            beats_df["time_s"] = (beats_df["timestamp_ms"] - t0) / 1000.0 if not beats_df.empty else np.array([])
            if not ppg_df.empty:
                ppg_df["time_s"] = (ppg_df["timestamp_ms"] - t0) / 1000.0

            duration_s, actual_hz = _compute_rate(scg_df)
            fs_infer = self.override_hz_spin.value() if self.override_fs_check.isChecked() else actual_hz
            if fs_infer <= 0:
                failed_paths.append((path, "Invalid sampling rate inferred"))
                continue

            scg_raw = scg_df["z_g"].to_numpy(dtype=float)
            scg_proc_full, fs_proc = _processing_signal(
                scg_raw,
                fs_infer,
                float(self.target_fs_spin.value()),
                self.preprocessing_mode.currentText(),
            )

            beat_times_s = beats_df["time_s"].to_numpy(dtype=float) if len(beats_df) > 0 else np.array([], dtype=float)
            ppg_info = _current_ppg_info(
                ppg_df,
                beat_times_s,
                self.beat_source_combo.currentText(),
                self.ppg_bp_low_spin.value(),
                self.ppg_bp_high_spin.value(),
                self.ppg_max_bpm_spin.value(),
                self.ppg_prom_spin.value(),
                fs_proc,
            )

            max_t = float(scg_df["time_s"].iloc[-1]) if not scg_df.empty else 0.0
            if max_t <= 0:
                failed_paths.append((path, "Record duration invalid"))
                continue

            inputs = self._base_params()
            inputs.update({
                "scg_proc_full": scg_proc_full,
                "scg_raw": scg_raw,
                "fs_proc": fs_proc,
                "fs_infer": fs_infer,
                "trim_start": 0.0,
                "trim_end": max_t,
                "beat_times_s": ppg_info.get("beat_times_s", np.array([], dtype=float)),
                "ppg_peaks_ref": ppg_info.get("ppg_peaks_ref", np.array([], dtype=int)),
                "ppg_peaks_full": ppg_info.get("ppg_peaks_full", np.array([], dtype=int)),
                "ppg_peak_times_s": ppg_info.get("ppg_peak_times_s", np.array([], dtype=float)),
                "ref_fs": ppg_info.get("ref_fs", 100.0),
                "show_sqa_overlay": self.show_sqa_overlay.isChecked(),
                "sqa_segment_seconds": self.sqa_segment_spin.value(),
                "min_flags_to_reject": self.min_flags_spin.value(),
                "kurt_thresh": self.kurt_thresh_spin.value(),
                "zcr_low": self.zcr_low_spin.value(),
                "zcr_high": self.zcr_high_spin.value(),
                "env_thresh": self.env_thresh_spin.value(),
                "rms_low_percentile": self.rms_low_percentile_spin.value(),
                "rms_high_percentile": self.rms_high_percentile_spin.value(),
                "rms_low_mad_mult": self.rms_low_mad_spin.value(),
                "rms_high_mad_mult": self.rms_high_mad_spin.value(),
                "exclude_bad_windows": self.exclude_bad_windows_check.isChecked(),
                "bad_window_fraction_threshold": self.bad_window_fraction_spin.value(),
                "use_iqr_filter": self.use_iqr_filter_check.isChecked(),
                "svmd_alpha": self.svmd_alpha_spin.value(),
                "prominence_factor": self.prominence_spin.value(),
                "power_exp": self.power_spin.value(),
                "save_json_output": self.save_json_check.isChecked(),
                "save_ppg_json_output": self.save_ppg_json_check.isChecked(),
                "output_folder": self.output_folder_edit.text().strip() or "Saved_Peaks",
                "beat_source": self.beat_source_combo.currentText(),
                "file_label": path.stem,
            })

            try:
                result = run_full_record_analysis(inputs)
            except Exception as exc:
                failed_paths.append((path, str(exc)))
                continue

            meta, _ = _read_metadata_for_csv(str(path))
            meta = meta or {}
            initials = (meta.get("patient_initials") or path.stem.split("_")[0]).upper()
            sex = meta.get("sex", "")
            bmi = meta.get("bmi", "")
            conds = meta.get("cardiac_conditions") or ["Normal"]
            if not isinstance(conds, list):
                conds = [str(conds)]
            conditions = "; ".join([str(c) for c in conds])

            ptt_best = result.get("ptt_best_segment")
            ptt_segment_corr = "N/A"
            if ptt_best and isinstance(ptt_best, dict):
                corr_val = ptt_best.get("corr")
                ptt_segment_corr = _metric_value(corr_val)

            sqa_rejected = "N/A"
            sqa_result = result.get("sqa_result_full_record")
            if sqa_result and "bad_mask" in sqa_result:
                sqa_rejected = int(np.sum(sqa_result.get("bad_mask", [])))

            recap_rows.append({
                "record": path.name,
                "initials": initials,
                "sex": sex,
                "conditions": conditions,
                "bmi": bmi,
                "duration_s": round(max_t, 2),
                "ao_peaks": int(len(result.get("all_ao_peaks", []))),
                "ppg_peaks": int(len(result.get("ppg_peaks_full_trim", []))),
                "interval_corr": _metric_value(result.get("correlation", np.nan)),
                "ptt_shift_s": _metric_value(result.get("ptt_seconds", np.nan), digits=5),
                "ptt_segment_corr": ptt_segment_corr,
                "sqa_rejected_segments": sqa_rejected,
                "sqa_skipped_windows": result.get("skipped_bad_windows", 0),
            })

        recap_csv_path = ""
        if self.batch_save_csv_check.isChecked():
            os.makedirs(out_dir, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            recap_csv_path = os.path.join(out_dir, f"batch_full_recap_{timestamp}.csv")
        headers = [
            "record",
            "initials",
            "sex",
            "conditions",
            "bmi",
            "duration_s",
            "ao_peaks",
            "ppg_peaks",
            "interval_corr",
            "ptt_shift_s",
            "ptt_segment_corr",
            "sqa_rejected_segments",
            "sqa_skipped_windows",
        ]

        if recap_rows and recap_csv_path:
            with open(recap_csv_path, "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=headers)
                writer.writeheader()
                writer.writerows(recap_rows)

        failed_details = [f"{p.name}: {err}" for p, err in failed_paths]
        summary = {
            "skipped": len(skipped_paths),
            "failed": len(failed_paths),
            "min_duration": min_duration,
            "csv_path": recap_csv_path if recap_rows else "",
            "headers": headers,
            "failed_details": failed_details,
            "message": "No eligible records to analyze.",
        }

        self._render_batch_recap(recap_rows, summary)
        if hasattr(self, "batch_full_status"):
            status_text = f"Batch full analysis: {len(recap_rows)}"
            if recap_rows:
                if recap_csv_path:
                    status_text += f" | Recap: {os.path.relpath(recap_csv_path, script_dir)}"
                else:
                    status_text += " | Recap: not saved"
            self.batch_full_status.setText(status_text)

        summary_text = (
            f"Processed: {len(recap_rows)}\n"
            f"Skipped (duration < {min_duration:.1f}s): {len(skipped_paths)}\n"
            f"Failed: {len(failed_paths)}"
        )
        QMessageBox.information(self, "Batch full analysis complete", summary_text)

    def _render_window_result(self, result: dict):
        self.window_raw_plot.clear()
        self.window_filtered_plot.clear()
        self.window_decomposed_plot.clear()
        self.window_reconstructed_plot.clear()
        self.window_power7_plot.clear()
        self.window_detected_power7_plot.clear()
        self.window_peaks_original_plot.clear()

        time_axis = result.get("time_axis", np.array([]))
        scg_window = result.get("scg_window", np.array([]))
        scg_raw_window_resampled = result.get("scg_raw_window_resampled", np.array([]))
        modes = result.get("modes", np.array([]))
        selected_idx = result.get("selected_idx", np.array([], dtype=int))
        center_freq_hz = result.get("center_freq_hz", np.array([]))
        s_ao = result.get("s_ao", np.array([]))
        s_ao_7 = result.get("s_ao_7", np.array([]))
        envelope = result.get("envelope", np.array([]))
        smoothed_env = result.get("smoothed_env", np.array([]))
        peaks = result.get("peaks", np.array([], dtype=int))
        ppg_peaks_window = result.get("ppg_peaks_window", np.array([], dtype=int))

        # 1. Raw signal
        ax = self.window_raw_plot.axes
        if len(scg_raw_window_resampled) > 0:
            ax.plot(time_axis, scg_raw_window_resampled, color="#7f8c8d", linewidth=1.2, label="Raw SCG (z-axis)")
            ax.legend(loc="upper right")
        else:
            ax.text(0.5, 0.5, "Raw signal not available", ha="center", va="center", transform=ax.transAxes)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.25)
        self.window_raw_plot.draw()

        # 2. Filtered signal
        ax = self.window_filtered_plot.axes
        ax.plot(time_axis, scg_window, color="#1f3a93", linewidth=1.3, label="Filtered SCG")
        ax.legend(loc="upper right")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.25)
        self.window_filtered_plot.draw()

        # 3. Decomposed SVMD Modes
        ax = self.window_decomposed_plot.axes
        if len(modes) > 0:
            max_amp = np.max(np.abs(modes))
            spacing = max_amp * 1.5 if max_amp > 0 else 1.0
            for idx, mode in enumerate(modes):
                offset = -idx * spacing
                is_selected = idx in selected_idx
                freq = center_freq_hz[idx] if idx < len(center_freq_hz) else 0.0
                color = "#e74c3c" if is_selected else "#7f8c8d"
                label = f"Mode {idx} ({freq:.2f} Hz) [Selected]" if is_selected else f"Mode {idx} ({freq:.2f} Hz)"
                ax.plot(time_axis, mode + offset, color=color, linewidth=1.1, label=label)
                ax.axhline(offset, color="gray", linestyle=":", alpha=0.3)
            ax.legend(loc="upper right", fontsize=8)
            selected_str = ", ".join([f"Mode {i} ({center_freq_hz[i]:.1f} Hz)" for i in selected_idx])
            ax.set_title(f"3. SVMD Decomposed Modes (Selected: {selected_str if selected_str else 'None'})")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude (offset)")
        ax.grid(True, alpha=0.25)
        self.window_decomposed_plot.draw()

        # 4. Reconstructed AO Signal
        ax = self.window_reconstructed_plot.axes
        ax.plot(time_axis, s_ao, color="#2c3e50", linewidth=1.2, label="Reconstructed AO Signal")
        ax.legend(loc="upper right")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.25)
        self.window_reconstructed_plot.draw()

        # 5. Reconstructed Signal after 7th Power
        ax = self.window_power7_plot.axes
        power_exp = int(self.power_spin.value())
        ax.plot(time_axis, s_ao_7, color="#8e44ad", linewidth=1.2, label=f"AO Signal ({power_exp}th Power)")
        ax.legend(loc="upper right")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.25)
        self.window_power7_plot.draw()

        # 6. Detected Peaks at 7th Power (Envelope)
        ax = self.window_detected_power7_plot.axes
        ax.plot(time_axis, s_ao_7, color="#ddd", linewidth=1.0, label="7th Power Signal", alpha=0.7)
        ax.plot(time_axis, envelope, color="#2ecc71", linewidth=1.1, label="Hilbert Envelope")
        ax.plot(time_axis, smoothed_env, color="#f39c12", linewidth=1.3, label="Smoothed Envelope")
        if len(peaks) > 0:
            ax.scatter(time_axis[peaks], smoothed_env[peaks], s=35, color="red", zorder=5, label="Detected Peaks")
        ax.legend(loc="upper right")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.25)
        self.window_detected_power7_plot.draw()

        # 7. Original SCG Signal with Detected Peaks
        ax = self.window_peaks_original_plot.axes
        if len(scg_raw_window_resampled) > 0:
            ax.plot(time_axis, scg_raw_window_resampled, color="#7f8c8d", linewidth=1.2, label="Raw SCG")
            if len(peaks) > 0:
                ax.scatter(time_axis[peaks], scg_raw_window_resampled[peaks], s=35, color="red", zorder=5, label="AO Peaks on Raw")
        else:
            ax.plot(time_axis, scg_window, color="#1f3a93", linewidth=1.3, label="Filtered SCG")
            if len(peaks) > 0:
                ax.scatter(time_axis[peaks], scg_window[peaks], s=35, color="red", zorder=5, label="AO Peaks on Filtered")
        
        # Also overlay PPG vertical lines as reference like before
        if len(ppg_peaks_window) > 0:
            for bt in time_axis[ppg_peaks_window]:
                ax.axvline(float(bt), color="#27ae60", linestyle="--", linewidth=1)
            # Add PPG dummy line for the legend
            ax.plot([], [], color="#27ae60", linestyle="--", linewidth=1, label="PPG Beat Reference")

        ax.legend(loc="upper right")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.25)
        self.window_peaks_original_plot.draw()

        rows = []
        comp = result.get("comparison") or {}
        for key in ["correlation", "rmse", "mae", "mean_diff", "std_diff"]:
            if key in comp:
                rows.append((key, comp[key]))
        detection = result.get("detection_metrics")
        if detection:
            rows.extend([(k, detection.get(k)) for k in ["TP", "FP", "FN", "SE", "P", "ACC", "DER"]])
        self._populate_key_value_table(self.window_metrics_table, rows)

    def _render_full_result(self, result: dict):
        for plot in [self.full_raw_plot, self.full_proc_plot, self.full_ppg_plot, self.full_interval_plot, self.full_ba_plot, self.full_corr_plot, self.full_shift_plot]:
            plot.clear()

        full_time_axis = result.get("full_time_axis", np.array([]))
        scg_raw_display = result.get("scg_raw_display", np.array([]))
        scg_proc_trim = result.get("scg_proc_trim", np.array([]))
        ppg_peaks_full_trim = result.get("ppg_peaks_full_trim", np.array([], dtype=int))
        original_ppg_peaks_full_trim = result.get("original_ppg_peaks_full_trim", np.array([], dtype=int))
        ppg_intervals_full = result.get("ppg_intervals_full", np.array([]))
        ppg_interval_times_full = result.get("ppg_interval_times_full", np.array([]))
        all_ao_peaks = result.get("all_ao_peaks", np.array([], dtype=int))
        all_ao_intervals = result.get("all_ao_intervals", np.array([]))
        all_ao_intervals_times = result.get("all_ao_intervals_times", np.array([]))
        detection_metrics_full = result.get("detection_metrics_full")
        sample_bad_mask_full_record = result.get("sample_bad_mask_full_record")
        ppg_vis_filtered = self.ppg_info.get("ppg_vis_filtered")
        ppg_time_s = self.ppg_info.get("ppg_time_s", np.array([]))
        ppg_vis_peaks_idx = self.ppg_info.get("ppg_vis_peaks_idx", np.array([], dtype=int))
        trim_start = self.trim_start_spin.value()

        ax = self.full_raw_plot.axes
        ax.plot(full_time_axis, scg_raw_display, color="#7f8c8d", linewidth=1.0, label="SCG Raw")
        if len(all_ao_peaks) > 0:
            ax.scatter(full_time_axis[all_ao_peaks], scg_raw_display[all_ao_peaks], s=18, color="red", label="AO Peaks")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right")
        self.full_raw_plot.draw()

        ax = self.full_proc_plot.axes
        if sample_bad_mask_full_record is not None and self.show_sqa_overlay.isChecked():
            scg_good = np.where(~sample_bad_mask_full_record, scg_proc_trim, np.nan)
            scg_bad = np.where(sample_bad_mask_full_record, scg_proc_trim, np.nan)
            ax.plot(full_time_axis, scg_good, color="#1f3a93", linewidth=1.0, label="SCG Good")
            ax.plot(full_time_axis, scg_bad, color="red", linewidth=1.0, label="SCG Bad")
        else:
            ax.plot(full_time_axis, scg_proc_trim, color="#1f3a93", linewidth=1.0, label="SCG")
        if len(all_ao_peaks) > 0:
            ax.scatter(full_time_axis[all_ao_peaks], scg_proc_trim[all_ao_peaks], s=18, color="red", label="AO Peaks")
        if len(ppg_peaks_full_trim) > 0:
            ax.scatter(full_time_axis[ppg_peaks_full_trim], scg_proc_trim[ppg_peaks_full_trim], s=28, color="green", marker="x", label="PPG Beats")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right")
        self.full_proc_plot.draw()

        ax = self.full_ppg_plot.axes
        if ppg_vis_filtered is not None and len(ppg_vis_filtered) > 0:
            ax.plot(ppg_time_s, ppg_vis_filtered, color="#ff4757", linewidth=1.2, label="PPG Filtered")
            peaks_idx = ppg_vis_peaks_idx if self.beat_source_combo.currentText() in ("Detect from PPG raw", "Detect from PPG (SWT-MSP)") else _map_times_to_indices(ppg_time_s, self.beat_times_s)
            if len(peaks_idx) > 0:
                ax.scatter(ppg_time_s[peaks_idx], ppg_vis_filtered[peaks_idx], s=20, color="#00e5ff", label="PPG Peaks")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("PPG")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right")
        self.full_ppg_plot.draw()

        ax = self.full_interval_plot.axes
        ptt_best_segment = result.get("ptt_best_segment")  # dict with t_start, t_end, corr
        if len(ppg_interval_times_full) > 0:
            ax.plot(ppg_interval_times_full, ppg_intervals_full, color="green", linewidth=1.2, marker="o", markersize=3, label="PPG-PPG")
        if len(all_ao_intervals_times) > 0:
            ax.plot(all_ao_intervals_times, all_ao_intervals, color="red", linewidth=1.2, marker="o", markersize=3, label="AO-AO")
        # Highlight the best-correlation segment used to determine PTT
        if ptt_best_segment is not None:
            seg_t0 = ptt_best_segment["t_start"]   # already in absolute time
            seg_t1 = ptt_best_segment["t_end"]
            seg_corr = ptt_best_segment["corr"]
            ax.axvspan(seg_t0, seg_t1, alpha=0.15, color="#f9ca24", zorder=0, label=f"PTT Segment (r={seg_corr:.3f})")
            ax.axvline(seg_t0, color="#e67e22", linewidth=1.2, linestyle="--", zorder=1)
            ax.axvline(seg_t1, color="#e67e22", linewidth=1.2, linestyle="--", zorder=1)
            ax.text(
                (seg_t0 + seg_t1) / 2, 0.98,
                f"r={seg_corr:.3f}",
                ha="center", va="top", fontsize=8, color="#e67e22", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#fff9e6", edgecolor="#f9ca24", alpha=0.9),
                transform=ax.get_xaxis_transform(),
            )
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Interval (ms)")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right")
        self.full_interval_plot.draw()

        if len(result.get("mean_intervals", np.array([]))) > 0:
            mean_intervals = result.get("mean_intervals", np.array([]))
            diff_intervals = result.get("diff_intervals", np.array([]))
            mean_diff = result.get("mean_diff", np.nan)
            std_diff = result.get("std_diff", np.nan)
            ax = self.full_ba_plot.axes
            ax.scatter(mean_intervals, diff_intervals, s=18, color=(0, 0, 1, 0.45), label="Data points")
            if np.isfinite(mean_diff):
                ax.axhline(float(mean_diff), color="red", linewidth=2, label=f"Mean: {mean_diff:.1f} ms")
            if np.isfinite(std_diff):
                upper = mean_diff + 1.96 * std_diff
                lower = mean_diff - 1.96 * std_diff
                ax.axhline(float(upper), color="gray", linestyle="--", linewidth=1.2, label=f"+1.96 SD: {upper:.1f} ms")
                ax.axhline(float(lower), color="gray", linestyle="--", linewidth=1.2, label=f"-1.96 SD: {lower:.1f} ms")
            ax.set_xlabel("Mean of AO-AO and PPG-PPG (ms)")
            ax.set_ylabel("Difference (AO-AO - PPG-PPG) (ms)")
            ax.grid(True, alpha=0.25)
            ax.legend(loc="best")
            self.full_ba_plot.draw()

            ppg_vals = result.get("ppg_intervals_matched", np.array([]))
            ao_vals = result.get("ao_intervals_matched", np.array([]))
            if len(ppg_vals) > 0 and len(ao_vals) > 0:
                ax = self.full_corr_plot.axes
                ax.scatter(ppg_vals, ao_vals, s=18, color="green", label="Intervals")
                min_val = float(min(np.min(ppg_vals), np.min(ao_vals)))
                max_val = float(max(np.max(ppg_vals), np.max(ao_vals)))
                ax.plot([min_val, max_val], [min_val, max_val], color="red", linestyle="--", linewidth=2, label="Identity line")
                ax.set_xlabel("PPG-PPG Interval (ms)")
                ax.set_ylabel("AO-AO Interval (ms)")
                ax.grid(True, alpha=0.25)
                ax.legend(loc="best")
                self.full_corr_plot.draw()

        # Render the PPG peak shift alignment plot (Before vs After)
        ptt_seconds = result.get("ptt_seconds", 0.0)
        ptt_ms = ptt_seconds * 1000.0
        shift_ppg_align = bool(ptt_seconds > 0.0)
        
        ax = self.full_shift_plot.axes
        if len(scg_proc_trim) > 0 and len(full_time_axis) == len(scg_proc_trim):
            # Plot the entire SCG signal in neutral grey
            ax.plot(full_time_axis, scg_proc_trim, color="#7f8c8d", linewidth=1.0, label="SCG Signal")
            
            # Draw original PPG peaks as vertical red lines
            if len(original_ppg_peaks_full_trim) > 0:
                valid_orig_idx = original_ppg_peaks_full_trim[original_ppg_peaks_full_trim < len(scg_proc_trim)]
                _first = True
                for idx in valid_orig_idx:
                    ax.axvline(full_time_axis[idx], color="#ff4757", linewidth=0.8, linestyle="-",
                               alpha=0.7, label="Original PPG Peaks" if _first else "", zorder=2)
                    _first = False
            
            # Draw shifted PPG peaks as vertical green solid lines
            if shift_ppg_align and ptt_seconds > 0.0 and len(ppg_peaks_full_trim) > 0:
                valid_shift_idx = ppg_peaks_full_trim[ppg_peaks_full_trim < len(scg_proc_trim)]
                _first = True
                for idx in valid_shift_idx:
                    ax.axvline(full_time_axis[idx], color="#2ed573", linewidth=0.8, linestyle="-",
                               alpha=0.7, label="Shifted PPG Peaks" if _first else "", zorder=3)
                    _first = False
            
            if shift_ppg_align and ptt_seconds > 0.0:
                ax.set_title(f"PPG Peak Shift Alignment (Shifted by {ptt_ms:.1f} ms)", fontsize=9)
            else:
                ax.set_title("PPG Peak Shift Alignment (No Shift Applied)", fontsize=9)
                    
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("SCG Amplitude")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right")
        self.full_shift_plot.draw()

        self._fill_full_tables(result, detection_metrics_full)

    def _fill_full_tables(self, result: dict, detection_metrics_full: dict):
        paper_metrics = result.get("paper_metrics") or {}
        ptt_metrics = result.get("ptt_metrics") or {}
        interval_rows = []
        
        ptt_seconds = result.get("ptt_seconds", 0.0)
        interval_rows.append(("PTT Shift Alignment (ms)", ptt_seconds * 1000.0))
        
        for key in ["correlation", "rmse", "mae", "mean_diff", "std_diff"]:
            if key in result:
                interval_rows.append((key, result.get(key)))
        for key in ["mean_scg_hr", "mean_ref_hr", "ARE", "AAE", "AAEP", "ba_bias", "ba_upper_loa", "ba_lower_loa"]:
            if key in paper_metrics:
                interval_rows.append((key, paper_metrics.get(key)))
        for key in ["mean_ptt_ms", "std_ptt_ms", "ptt_rr_correlation"]:
            if key in ptt_metrics:
                interval_rows.append((key, ptt_metrics.get(key)))
        self._populate_key_value_table(self.full_metrics_table, interval_rows)

        if detection_metrics_full:
            detect_rows = [(k, detection_metrics_full.get(k)) for k in ["TP", "FP", "FN", "SE", "P", "ACC", "DER"]]
            self._populate_key_value_table(self.detect_metrics_table, detect_rows)
            fp_times = detection_metrics_full.get("fp_times_s", np.array([]))
            fn_times = detection_metrics_full.get("fn_times_s", np.array([]))
            fp_peaks = detection_metrics_full.get("fp_peaks", np.array([]))
            fn_peaks = detection_metrics_full.get("fn_peaks", np.array([]))
            detect_df = pd.DataFrame()
            if len(fp_times) > 0:
                detect_df = pd.concat([detect_df, pd.DataFrame({"type": ["FP"] * len(fp_times), "sample_idx": fp_peaks, "time_s": fp_times})], ignore_index=True)
            if len(fn_times) > 0:
                detect_df = pd.concat([detect_df, pd.DataFrame({"type": ["FN"] * len(fn_times), "sample_idx": fn_peaks, "time_s": fn_times})], ignore_index=True)
            self._fill_table(self.detection_errors_table, detect_df)
        else:
            self.detect_metrics_table.clear()
            self.detection_errors_table.clear()

        ao_removed = result.get("iqr_removed_ao_centers_s", np.array([]))
        ppg_removed = result.get("iqr_removed_ppg_centers_s", np.array([]))
        if len(ao_removed) > 0 or len(ppg_removed) > 0:
            df = pd.concat([
                pd.DataFrame({"type": ["AO"] * len(ao_removed), "center_s": ao_removed + self.trim_start_spin.value()}),
                pd.DataFrame({"type": ["PPG"] * len(ppg_removed), "center_s": ppg_removed + self.trim_start_spin.value()}),
            ], ignore_index=True)
            self._fill_table(self.iqr_table, df)
        else:
            self.iqr_table.clear()

    def _populate_key_value_table(self, table: QTableWidget, rows):
        table.clear()
        table.setRowCount(len(rows))
        table.setColumnCount(2)
        table.setHorizontalHeaderLabels(["Metric", "Value"])
        for row_index, (key, value) in enumerate(rows):
            table.setItem(row_index, 0, QTableWidgetItem(str(key)))
            if isinstance(value, float):
                text = f"{value:.4f}" if np.isfinite(value) else "nan"
            else:
                text = str(value)
            table.setItem(row_index, 1, QTableWidgetItem(text))
        table.resizeColumnsToContents()

    def _fill_table(self, table: QTableWidget, df: pd.DataFrame):
        _table_from_dataframe(table, df)

    # ═══════════════════════════════════════════════════════════════════════════
    # Capture & Serial Processing Methods
    # ═══════════════════════════════════════════════════════════════════════════

    def _edit_subject(self):
        if self._is_recording:
            QMessageBox.warning(self, "Recording Active",
                "Cannot change subject information during an active recording.")
            return
        dlg = SubjectDialog(self, existing=self._subject)
        if dlg.exec_() == QDialog.Accepted:
            self._subject = dlg.get_metadata()
            self._update_subject_display()
            self._rec_btn.setEnabled(self._reader is not None)

    def _update_subject_display(self):
        if self._subject is None:
            self._subj_lbl.setText("No subject loaded")
            self._subj_cond_lbl.setText("")
            return
        s = self._subject
        self._subj_lbl.setText(
            f"{s['initials']}  |  Age {s['age']}  |  {s['sex']}\n"
            f"BMI {s['bmi']}  ({s['weight_kg']} kg, {s['height_cm']} cm)"
        )
        if s.get('normal', True) or not s.get('conditions'):
            self._subj_cond_lbl.setText("Normal cardiac function")
        else:
            self._subj_cond_lbl.setText("\n".join(s['conditions']))

    def _refresh_ports(self):
        self._port_combo.clear()
        ports = serial.tools.list_ports.comports()
        for p in ports:
            desc = (p.description or '')[:32]
            self._port_combo.addItem(f"{p.device}  {desc}", userData=p.device)
        if not ports:
            self._port_combo.addItem("No ports found")

    def _on_connect(self):
        port = self._port_combo.currentData()
        if not port:
            return
        self._reader = SerialReader(port)
        self._reader.error.connect(self._on_serial_error)
        self._thread = ReaderThread(self._reader)
        self._thread.start()
        self._connect_btn.setEnabled(False)
        self._stop_btn.setEnabled(True)
        self._status_lbl.setText("CONNECTED")
        self._status_lbl.setObjectName("status_ok")
        self._status_lbl.style().unpolish(self._status_lbl)
        self._status_lbl.style().polish(self._status_lbl)
        self._ingest_timer.start(20)
        self._rate_timer.start(1000)
        if self._subject is not None:
            self._rec_btn.setEnabled(True)

    def _on_disconnect(self):
        if self._is_recording:
            self._stop_recording()
        if self._thread:
            if self._reader:
                try:
                    self._reader.error.disconnect(self._on_serial_error)
                except TypeError:
                    pass
            self._thread.stop()
            self._thread = None
        self._reader = None
        self._ingest_timer.stop()
        self._rate_timer.stop()
        self._connect_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self._rec_btn.setEnabled(False)
        self._status_lbl.setText("DISCONNECTED")
        self._status_lbl.setObjectName("status_err")
        self._status_lbl.style().unpolish(self._status_lbl)
        self._status_lbl.style().polish(self._status_lbl)

    def _on_serial_error(self, msg: str):
        if self._thread is None:
            return
        self._status_lbl.setText("ERROR")
        self._status_lbl.setObjectName("status_err")
        self._status_lbl.style().unpolish(self._status_lbl)
        self._status_lbl.style().polish(self._status_lbl)
        QMessageBox.critical(self, "Serial Error", msg)
        self._on_disconnect()

    def _reset_filter_state(self):
        n = self._bpf_sos.shape[0]
        self._zi_x = np.zeros((n, 2), dtype=np.float64)
        self._zi_y = np.zeros((n, 2), dtype=np.float64)
        self._zi_z = np.zeros((n, 2), dtype=np.float64)
        m = self._notch_sos.shape[0]
        self._zi_nx = np.zeros((m, 2), dtype=np.float64)
        self._zi_ny = np.zeros((m, 2), dtype=np.float64)
        self._zi_nz = np.zeros((m, 2), dtype=np.float64)

    def _apply_filter(self, xv, yv, zv):
        xo, self._zi_x = sosfilt(self._bpf_sos, [xv], zi=self._zi_x)
        yo, self._zi_y = sosfilt(self._bpf_sos, [yv], zi=self._zi_y)
        zo, self._zi_z = sosfilt(self._bpf_sos, [zv], zi=self._zi_z)
        if self._notch_on:
            xo, self._zi_nx = sosfilt(self._notch_sos, xo, zi=self._zi_nx)
            yo, self._zi_ny = sosfilt(self._notch_sos, yo, zi=self._zi_ny)
            zo, self._zi_nz = sosfilt(self._notch_sos, zo, zi=self._zi_nz)
        return float(xo[0]), float(yo[0]), float(zo[0])

    def _on_filter_toggled(self, checked: bool):
        self._filter_on = checked
        self._notch_cb.setEnabled(checked)
        if not checked:
            self._notch_cb.setChecked(False)
        self._reset_filter_state()
        self._apply_scg_yrange()

    def _on_notch_toggled(self, checked: bool):
        self._notch_on = checked
        self._reset_filter_state()

    def _on_artifact_toggled(self, checked: bool):
        self._artifact_rejection_on = checked
        self._ar_buf_x[:] = 0.0
        self._ar_buf_y[:] = 0.0
        self._ar_buf_z[:] = 0.0
        self._ar_idx  = 0
        self._ar_full = False
        self._ar_prev = None

    def _artifact_reject(self, xg: float, yg: float, zg: float):
        AR_THRESHOLD = 8.0
        MIN_SAMPLES  = self._ar_win // 2

        self._ar_buf_x[self._ar_idx] = xg
        self._ar_buf_y[self._ar_idx] = yg
        self._ar_buf_z[self._ar_idx] = zg
        self._ar_idx = (self._ar_idx + 1) % self._ar_win
        if self._ar_idx == 0:
            self._ar_full = True

        n_valid = self._ar_win if self._ar_full else self._ar_idx
        if n_valid < MIN_SAMPLES or self._ar_prev is None:
            self._ar_prev = (xg, yg, zg)
            return xg, yg, zg

        buf_x = self._ar_buf_x if self._ar_full else self._ar_buf_x[:n_valid]
        buf_y = self._ar_buf_y if self._ar_full else self._ar_buf_y[:n_valid]
        buf_z = self._ar_buf_z if self._ar_full else self._ar_buf_z[:n_valid]

        med_x = np.median(buf_x);  mad_x = np.median(np.abs(buf_x - med_x))
        med_y = np.median(buf_y);  mad_y = np.median(np.abs(buf_y - med_y))
        med_z = np.median(buf_z);  mad_z = np.median(np.abs(buf_z - med_z))

        is_artifact = (
            abs(xg - med_x) > AR_THRESHOLD * max(mad_x, 0.001) or
            abs(yg - med_y) > AR_THRESHOLD * max(mad_y, 0.001) or
            abs(zg - med_z) > AR_THRESHOLD * max(mad_z, 0.001)
        )

        if is_artifact:
            self._ar_rejected_count += 1
            px, py, pz = self._ar_prev
            self._ar_buf_x[(self._ar_idx - 1) % self._ar_win] = px
            self._ar_buf_y[(self._ar_idx - 1) % self._ar_win] = py
            self._ar_buf_z[(self._ar_idx - 1) % self._ar_win] = pz
            return px, py, pz

        self._ar_prev = (xg, yg, zg)
        return xg, yg, zg

    def _apply_scg_yrange(self):
        for pw in self._plots:
            vb = pw.getViewBox()
            if self._filter_on:
                vb.setYRange(-1.0, 1.0, padding=0.05)
                vb.setAutoVisible(y=False)
                vb.enableAutoRange(axis='y', enable=False)
            else:
                vb.enableAutoRange(axis='y', enable=True)

    def _set_host_time(self, checked: bool):
        self._use_host_time = checked
        self._plot_dirty = True

    def _drain_serial(self):
        if not self._reader:
            return
        batch = self._reader.drain()
        if batch is None:
            return
        scg_samples, ppg_samples, beat_timestamps, parse_errors = batch

        if len(scg_samples)  > 256: scg_samples  = scg_samples[-256:]
        if len(ppg_samples)  > 100: ppg_samples  = ppg_samples[-100:]
        if len(beat_timestamps) > 20: beat_timestamps = beat_timestamps[-20:]

        self._ingest(scg_samples, ppg_samples, beat_timestamps, parse_errors)

    def _ingest(self, scg_samples, ppg_samples, beat_timestamps, parse_errors):
        self._parse_err_count += int(parse_errors)
        scg_dt  = 1000.0 / SAMPLE_RATE
        ppg_dt  = 1000.0 / PPG_SAMPLE_RATE
        now_ms  = time.monotonic() * 1000.0

        for ts, x_raw, y_raw, z_raw in scg_samples:
            if self._scg_host_clock_ms is None:
                self._scg_host_clock_ms = now_ms
            else:
                self._scg_host_clock_ms += scg_dt

            xg = raw_to_g(x_raw)
            yg = raw_to_g(y_raw)
            zg = raw_to_g(z_raw)
            if self._artifact_rejection_on:
                xg, yg, zg = self._artifact_reject(xg, yg, zg)
            if self._filter_on:
                xg, yg, zg = self._apply_filter(xg, yg, zg)

            hts = int(self._scg_host_clock_ms)
            its = int(ts)

            self._rb_scg_ts.append(its)
            self._rb_scg_hts.append(hts)
            self._rb_scg_x.append(xg)
            self._rb_scg_y.append(yg)
            self._rb_scg_z.append(zg)

            self._dq_scg_ts.append(its)
            self._dq_scg_hts.append(hts)
            self._dq_scg_x.append(xg)
            self._dq_scg_y.append(yg)
            self._dq_scg_z.append(zg)

            self._sample_count  += 1
            self._rate_count    += 1

            if self._is_recording and self._async_writer:
                row = {
                    'timestamp_ms': its,
                    'host_time_ms': hts,
                    'x_g': f"{xg:.6f}",
                    'y_g': f"{yg:.6f}",
                    'z_g': f"{zg:.6f}",
                    'beat_event': 0,
                    'ibi_ms':     '',
                    'ppg_raw':    '',
                }
                self._async_writer.write(row)
                self._record_samples += 1
                if self._record_first_ts is None:
                    self._record_first_ts = its
                self._record_last_ts = its

        for ts, ppg_raw in ppg_samples:
            if self._ppg_host_clock_ms is None:
                self._ppg_host_clock_ms = now_ms
            else:
                self._ppg_host_clock_ms += ppg_dt

            hts = int(self._ppg_host_clock_ms)
            self._rb_ppg_ts.append(int(ts))
            self._rb_ppg_hts.append(hts)
            self._rb_ppg.append(ppg_norm(float(ppg_raw)))

            if self._is_recording and self._async_writer:
                self._async_writer.write({
                    'timestamp_ms': int(ts),
                    'host_time_ms': hts,
                    'x_g': '', 'y_g': '', 'z_g': '',
                    'beat_event': 0,
                    'ibi_ms':     '',
                    'ppg_raw':    int(ppg_raw),
                })

        for ts in beat_timestamps:
            self._beat_ts.append(int(ts))
            hts = int(time.monotonic() * 1000.0)
            self._beat_hts.append(hts)
            ibi_ms = ''
            if self._last_beat_ts is not None:
                interval = int(ts) - self._last_beat_ts
                if 300 < interval < 2000:
                    self._beat_intervals.append(interval)
                    ibi_ms = interval
            self._last_beat_ts  = int(ts)
            self._last_beat_hts = hts

            if self._is_recording and self._async_writer:
                self._async_writer.write({
                    'timestamp_ms': int(ts),
                    'host_time_ms': hts,
                    'x_g': '', 'y_g': '', 'z_g': '',
                    'beat_event': 1,
                    'ibi_ms':     ibi_ms,
                    'ppg_raw':    '',
                })

        self._plot_dirty = True
        if beat_timestamps:
            self._segment_dirty = True
        self._refresh_stats()

    def _on_plot_timer(self):
        if not self._plot_dirty:
            return
        self._refresh_scg_plots()
        self._refresh_ppg_plot()
        if self._segment_dirty:
            self._refresh_segment_plot()
            self._segment_dirty = False
        self._plot_dirty = False

    def _decimate(self, t: np.ndarray, y: np.ndarray):
        if len(y) <= MAX_PLOT_POINTS:
            return t, y
        step = max(1, len(y) // MAX_PLOT_POINTS)
        return t[::step], y[::step]

    def _refresh_scg_plots(self):
        n = self._rb_scg_ts.valid_count
        if n < 2:
            return

        rb_ts         = self._rb_scg_hts  if self._use_host_time else self._rb_scg_ts
        beat_src      = self._beat_hts    if self._use_host_time else self._beat_ts
        ts_arr        = rb_ts.to_array(n)
        now_ts        = int(ts_arr[-1])
        t_axis        = (ts_arr - now_ts).astype(np.float32) / 1000.0

        signal_arrs = [
            self._rb_scg_x.to_array(n),
            self._rb_scg_y.to_array(n),
            self._rb_scg_z.to_array(n),
        ]

        beats_changed = (beat_src != self._beat_ts_snapshot)

        for i, (curve, arr) in enumerate(zip(self._curves, signal_arrs)):
            xt, yv = self._decimate(t_axis, arr)
            curve.setData(xt, yv)

            pw = self._plots[i]
            if beats_changed:
                for _, line in self._beat_line_cache[i]:
                    pw.removeItem(line)
                self._beat_line_cache[i].clear()
                for b_ts in beat_src[-30:]:
                    age_s = (now_ts - b_ts) / 1000.0
                    if 0.0 <= age_s <= WINDOW_SECS:
                        line = pg.InfiniteLine(
                            pos=-age_s, angle=90,
                            pen=pg.mkPen(ACCENT2, width=1,
                                         style=Qt.DashLine, cosmetic=True)
                        )
                        pw.addItem(line)
                        self._beat_line_cache[i].append((b_ts, line))
            else:
                for b_ts, line in self._beat_line_cache[i]:
                    age_s = (now_ts - b_ts) / 1000.0
                    line.setPos(-age_s if 0.0 <= age_s <= WINDOW_SECS
                                else -(WINDOW_SECS + 1))

        if beats_changed:
            self._beat_ts_snapshot = list(beat_src)

    def _refresh_ppg_plot(self):
        n = self._rb_ppg_ts.valid_count
        if n < 2:
            return
        rb_ts  = self._rb_ppg_hts if self._use_host_time else self._rb_ppg_ts
        ts_arr = rb_ts.to_array(n)
        t_axis = (ts_arr - int(ts_arr[-1])).astype(np.float32) / 1000.0
        ppg    = self._rb_ppg.to_array(n)
        xt, yv = self._decimate(t_axis, ppg)
        self._ppg_curve.setData(xt, yv)

    def _refresh_segment_plot(self):
        beat_src = self._beat_hts if self._use_host_time else self._beat_ts
        if len(beat_src) < 2:
            for c in self._segment_curves:
                c.setData([], [])
            return

        start_ts = beat_src[-2]
        end_ts   = beat_src[-1]
        if end_ts <= start_ts:
            return

        dq_ts  = self._dq_scg_hts if self._use_host_time else self._dq_scg_ts
        ts_arr = np.array(dq_ts, dtype=np.int64)
        mask   = (ts_arr >= start_ts) & (ts_arr <= end_ts)
        if np.count_nonzero(mask) < 2:
            return

        seg_t = (ts_arr[mask] - start_ts).astype(np.float32) / 1000.0
        seg_x = np.array(self._dq_scg_x, dtype=np.float32)[mask]
        seg_y = np.array(self._dq_scg_y, dtype=np.float32)[mask]
        seg_z = np.array(self._dq_scg_z, dtype=np.float32)[mask]

        if len(seg_t) > MAX_PLOT_POINTS:
            step = max(1, len(seg_t) // MAX_PLOT_POINTS)
            seg_t = seg_t[::step]
            seg_x = seg_x[::step]
            seg_y = seg_y[::step]
            seg_z = seg_z[::step]

        self._segment_curves[0].setData(seg_t, seg_x)
        self._segment_curves[1].setData(seg_t, seg_y)
        self._segment_curves[2].setData(seg_t, seg_z)
        if len(seg_t):
            self._segment_plot.setXRange(0.0, float(seg_t[-1]), padding=0.02)
        seg_vb = self._segment_plot.getViewBox()
        if self._filter_on:
            seg_vb.setYRange(-1.0, 1.0, padding=0.05)
            seg_vb.enableAutoRange(axis='y', enable=False)
        else:
            seg_vb.enableAutoRange(axis='y', enable=True)

    def _refresh_stats(self):
        self._stat_beats.setText(str(len(self._beat_ts)))
        self._stat_lost.setText(str(self._parse_err_count))
        self._stat_ar.setText(str(self._ar_rejected_count))
        if len(self._beat_intervals) >= 2:
            bpm = 60000.0 / float(np.mean(self._beat_intervals))
            self._bpm_label.setText(f"{bpm:.0f}")
        else:
            self._bpm_label.setText("--")

    def _update_rate(self):
        self._stat_rate.setText(f"{self._rate_count} Hz")
        self._rate_count = 0

    def _toggle_recording(self):
        if self._is_recording:
            reply = QMessageBox.question(
                self, "Stop Recording",
                "Stop the current recording session?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No
            )
            if reply == QMessageBox.Yes:
                self._stop_recording()
        else:
            self._start_recording()

    def _start_recording(self):
        if self._subject is None:
            QMessageBox.warning(self, "No Subject",
                "Please set subject information before recording.")
            return

        now = datetime.now()
        self._session_start_dt = now
        initials = self._subject['initials']

        script_dir   = os.path.dirname(os.path.abspath(__file__))
        root_dir     = os.path.join(script_dir, "SUBJECT_Data")
        date_dir     = os.path.join(root_dir, now.strftime("%Y-%m-%d"))
        os.makedirs(date_dir, exist_ok=True)

        ts_str       = now.strftime("%H%M%S")
        default_name = f"{initials}_{ts_str}.csv"
        path         = os.path.join(date_dir, default_name)

        if os.path.exists(path):
            base = os.path.splitext(default_name)[0]
            counter = 1
            while os.path.exists(os.path.join(date_dir, f"{base}_{counter}.csv")):
                counter += 1
            path = os.path.join(date_dir, f"{base}_{counter}.csv")

        s = self._subject
        cond_str = (', '.join(s['conditions']) if s['conditions'] else 'Normal')
        meta_lines = [
            f"SCG/PPG Recording  —  {now.strftime('%Y-%m-%d %H:%M:%S')}",
            f"patient_initials,{s['initials']}",
            f"age,{s['age']}",
            f"sex,{s['sex']}",
            f"weight_kg,{s['weight_kg']}",
            f"height_cm,{s['height_cm']}",
            f"bmi,{s['bmi']}",
            f"cardiac_conditions,{cond_str}",
            f"notes,{s.get('notes', '')}",
            f"sample_rate_scg_hz,{SAMPLE_RATE}",
            f"sample_rate_ppg_hz,{PPG_SAMPLE_RATE}",
            f"filter_enabled,{self._filter_on}",
            f"notch_50hz_enabled,{self._notch_on}",
        ]

        fieldnames = [
            'timestamp_ms', 'host_time_ms',
            'x_g', 'y_g', 'z_g',
            'beat_event', 'ibi_ms', 'ppg_raw',
        ]

        self._async_writer = AsyncCSVWriter(path, fieldnames, meta_lines)
        self._record_path     = path
        self._record_samples  = 0
        self._record_first_ts = None
        self._record_last_ts  = None
        self._record_elapsed  = 0
        self._is_recording    = True

        self._rec_btn.setText("⏹  STOP RECORDING")
        self._rec_time_lbl.setText("00:00")
        rel_path = os.path.relpath(path, script_dir)
        self._rec_info_lbl.setText(rel_path)
        self._status_lbl.setText("RECORDING")
        self._status_lbl.setObjectName("status_rec")
        self._status_lbl.style().unpolish(self._status_lbl)
        self._status_lbl.style().polish(self._status_lbl)
        self._rec_timer.start(1000)

        self._write_sidecar_json(path, s, now, cond_str)

    def _stop_recording(self):
        if not self._is_recording:
            return
        self._is_recording = False
        self._rec_timer.stop()

        writer = self._async_writer
        self._async_writer = None

        if writer:
            writer.close()

        actual_hz = 0.0
        if (self._record_samples >= 2
                and self._record_first_ts is not None
                and self._record_last_ts is not None):
            dur_s = (self._record_last_ts - self._record_first_ts) / 1000.0
            if dur_s > 0:
                actual_hz = (self._record_samples - 1) / dur_s

        diff_hz  = actual_hz - SAMPLE_RATE
        diff_pct = (diff_hz / SAMPLE_RATE * 100.0)
        elapsed  = self._record_elapsed

        self._rec_btn.setText("⏺  START RECORDING")
        self._status_lbl.setText("CONNECTED")
        self._status_lbl.setObjectName("status_ok")
        self._status_lbl.style().unpolish(self._status_lbl)
        self._status_lbl.style().polish(self._status_lbl)

        QMessageBox.information(
            self, "Session Complete",
            f"Saved to:\n{self._record_path}\n\n"
            f"SCG samples:    {self._record_samples}\n"
            f"Expected rate:  {SAMPLE_RATE} Hz\n"
            f"Actual rate:    {actual_hz:.2f} Hz\n"
            f"Δ rate:         {diff_hz:+.2f} Hz  ({diff_pct:+.2f}%)\n"
            f"Duration:       {elapsed // 60:02d}:{elapsed % 60:02d}"
        )
        self._refresh_workspace_files()

    def _write_sidecar_json(self, csv_path: str, s: dict,
                             dt: datetime, cond_str: str):
        json_path = os.path.splitext(csv_path)[0] + "_meta.json"
        meta = {
            "session_start": dt.isoformat(),
            "patient_initials": s['initials'],
            "age": s['age'],
            "sex": s['sex'],
            "weight_kg": s['weight_kg'],
            "height_cm": s['height_cm'],
            "bmi": s['bmi'],
            "cardiac_conditions": s['conditions'] if s['conditions'] else ["Normal"],
            "notes": s.get('notes', ''),
            "sample_rate_scg_hz": SAMPLE_RATE,
            "sample_rate_ppg_hz": PPG_SAMPLE_RATE,
            "filter_enabled": self._filter_on,
            "notch_50hz_enabled": self._notch_on,
        }
        try:
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(meta, f, indent=2)
        except OSError:
            pass

    def _tick_rec_timer(self):
        if not self._is_recording:
            return
        self._record_elapsed += 1
        mm = self._record_elapsed // 60
        ss = self._record_elapsed % 60
        self._rec_time_lbl.setText(f"{mm:02d}:{ss:02d}")

    def _clear_data(self):
        for rb in [self._rb_scg_x, self._rb_scg_y, self._rb_scg_z,
                   self._rb_scg_ts, self._rb_scg_hts,
                   self._rb_ppg, self._rb_ppg_ts, self._rb_ppg_hts]:
            rb.clear()
        for dq in [self._dq_scg_x, self._dq_scg_y, self._dq_scg_z,
                   self._dq_scg_ts, self._dq_scg_hts]:
            dq.clear()
        self._scg_host_clock_ms = None
        self._ppg_host_clock_ms = None
        self._reset_filter_state()
        self._beat_ts.clear()
        self._beat_hts.clear()
        self._beat_intervals.clear()
        self._last_beat_ts  = None
        self._last_beat_hts = None
        self._sample_count  = 0
        self._parse_err_count = 0
        self._ar_rejected_count = 0
        self._ar_buf_x[:] = 0.0
        self._ar_buf_y[:] = 0.0
        self._ar_buf_z[:] = 0.0
        self._ar_idx  = 0
        self._ar_full = False
        self._ar_prev = None
        self._beat_ts_snapshot = []
        for cache in self._beat_line_cache:
            cache.clear()
        for pw in self._plots:
            pw.clear()
        self._ppg_plot.clear()
        self._ppg_curve = self._ppg_plot.plot(
            [], [], pen=pg.mkPen(ACCENT2, width=1.5, cosmetic=True))
        for i, (color, c) in enumerate(zip(COLORS_SCG, self._curves)):
            self._curves[i] = self._plots[i].plot(
                [], [], pen=pg.mkPen(color, width=1.5, cosmetic=True))
        for c in self._segment_curves:
            c.setData([], [])
        self._bpm_label.setText("--")
        self._stat_beats.setText("0")
        self._stat_lost.setText("0")
        self._rate_count = 0

    def closeEvent(self, event):
        if self._is_recording:
            reply = QMessageBox.question(
                self, "Recording Active",
                "A recording is in progress. Stop and exit?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No
            )
            if reply == QMessageBox.No:
                event.ignore()
                return
        self._on_disconnect()
        event.accept()

    def _fill_table(self, table: QTableWidget, df: pd.DataFrame):
        _table_from_dataframe(table, df)


