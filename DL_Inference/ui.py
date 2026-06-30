import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import signal
import scipy.ndimage
from PyQt5.QtCore import Qt, QRectF
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QTextEdit, QFileDialog, QComboBox,
    QTabWidget, QScrollArea, QSizePolicy, QGroupBox, QFormLayout,
    QMessageBox, QProgressBar, QTextBrowser, QFrame, QCheckBox,
)
import pyqtgraph as pg

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("PYQTGRAPH_QT_LIB", "PyQt5")

from .app_config import resolve_path
from .constants import CLASS_NAMES_3, LABEL_COLS, TARGET_FS
from .model import HVDNet
from .data_loader import map_to_3class, load_ground_truth, labels_from_meta, load_segmented_labels, load_cleaned_patient, load_segmented_patient
from .utils import get_best_torch_device
from .inference import InferenceWorker


# Styling
# ═══════════════════════════════════════════════════════════════════════════════

BG       = "#f8fafc"
BG_PANEL = "#f1f5f9"
BG_CARD  = "#ffffff"
BG_INPUT = "#ffffff"
BORDER   = "#cbd5e1"
ACCENT   = "#2563eb"
ACCENT2  = "#ef4444"
GREEN    = "#10b981"
AMBER    = "#f59e0b"
MUTED    = "#94a3b8"
TEXT     = "#0f172a"
TEXT_DIM = "#64748b"

COLORS_SCG = [ACCENT, "#7c3aed", GREEN]
FONT_UI = "'Liberation Sans', 'DejaVu Sans', 'Arial', sans-serif"
FONT_MONO = "'Liberation Mono', 'DejaVu Sans Mono', 'Courier New', monospace"

STYLESHEET = f"""
QMainWindow, QWidget {{ background-color: {BG}; color: {TEXT}; font-family: {FONT_UI}; font-size: 11px; }}
QTabWidget::pane {{ border: 1px solid {BORDER}; background: {BG_CARD}; }}
QTabBar::tab {{ background: {BG}; color: {TEXT_DIM}; border: 1px solid {BORDER}; padding: 5px 14px; font-size: 10px; letter-spacing: 1px; }}
QTabBar::tab:selected {{ background: {BG_CARD}; color: {ACCENT}; border-bottom: 2px solid {ACCENT}; }}
QGroupBox {{ border: 1px solid {BORDER}; border-radius: 4px; margin-top: 8px; padding-top: 4px; font-size: 10px; color: {TEXT_DIM}; letter-spacing: 1px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 8px; color: {TEXT_DIM}; }}
QComboBox {{ background-color: {BG_INPUT}; color: {TEXT}; border: 1px solid {BORDER}; border-radius: 3px; padding: 4px 8px; }}
QComboBox::drop-down {{ border: none; }}
QComboBox QAbstractItemView {{ background-color: {BG_CARD}; color: {TEXT}; selection-background-color: {BORDER}; }}
QLineEdit {{ background-color: {BG_INPUT}; color: {TEXT}; border: 1px solid {BORDER}; border-radius: 3px; padding: 4px 6px; font-family: {FONT_MONO}; }}
QLineEdit:focus {{ border-color: {ACCENT}; }}
QPushButton {{ background-color: {BG_CARD}; color: {ACCENT}; border: 1px solid {ACCENT}; border-radius: 3px; padding: 6px 14px; font-weight: bold; letter-spacing: 1px; font-size: 10px; }}
QPushButton:hover {{ background-color: {ACCENT}; color: {BG}; }}
QPushButton:disabled {{ color: {MUTED}; border-color: {MUTED}; }}
QFrame#card {{ background-color: {BG_CARD}; border: 1px solid {BORDER}; border-radius: 4px; }}
QFrame#separator {{ background-color: {BORDER}; max-height: 1px; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ background: {BG}; width: 6px; border-radius: 3px; }}
QScrollBar::handle:vertical {{ background: {MUTED}; border-radius: 3px; min-height: 20px; }}
QLabel#section_title {{ color: {ACCENT}; font-size: 11px; font-weight: bold; letter-spacing: 3px; }}
QLabel#pred_value {{ color: {ACCENT}; font-size: 26px; font-weight: bold; font-family: {FONT_MONO}; }}
QLabel#pred_label {{ color: {TEXT_DIM}; font-size: 9px; letter-spacing: 2px; }}
"""


def make_plot(title=""):
    pw = pg.PlotWidget()
    pw.setBackground(BG_PANEL)
    pw.showGrid(x=False, y=True, alpha=0.15)
    for ax in ['left', 'bottom']:
        pw.getAxis(ax).setTextPen(pg.mkPen(TEXT_DIM))
        pw.getAxis(ax).setPen(pg.mkPen(BORDER))
    pw.setClipToView(True)
    pw.setDownsampling(auto=True, mode="peak")
    pw.setMenuEnabled(False)
    pw.setMouseEnabled(x=False, y=True)
    if title:
        pw.setTitle(f'<span style="color:{TEXT_DIM};font-size:9px;letter-spacing:2px;">{title}</span>')
    return pw


# ── Medical Grid Helpers ─────────────────────────────────────────────────────
# Standardized grid colors for different signal modalities.

ECG_GRID_PEN  = pg.mkPen("#FFA0A0", width=1)   # pink (standard ECG paper)
SCG_GRID_PEN  = pg.mkPen("#B0C0D8", width=1)   # blue-gray
PPG_GRID_PEN  = pg.mkPen("#A0D0A0", width=1)   # green-gray


def clear_grids(plot_item):
    """Remove all GridItem instances from a plot."""
    for item in plot_item.items[:]:
        if isinstance(item, pg.GridItem):
            plot_item.removeItem(item)


def setup_ecg_grid(plot_item):
    """Apply a standardized ECG grid (pink, 0.2s/0.5mV major, 0.04s/0.1mV minor).

    Grid x-spacing in seconds:
      - Minor x-spacing = 0.04 s  (= 1 small square)
      - Major x-spacing = 0.20 s  (= 1 large square)
      - Minor y-spacing = 0.1   (mV on standard ECG paper)
      - Major y-spacing = 0.5   (mV)
    """
    clear_grids(plot_item)
    plot_item.showGrid(x=False, y=False)

    minor = pg.GridItem(pen=pg.mkPen("#FFB0B0", width=2), textPen=None)
    minor.setTickSpacing(x=[0.04], y=[0.1])
    plot_item.addItem(minor)

    major = pg.GridItem(pen=pg.mkPen("#FF5050", width=2), textPen=None)
    major.setTickSpacing(x=[0.20], y=[0.5])
    plot_item.addItem(major)


def setup_ppg_grid(plot_item):
    """Apply a PPG-style grid (green tones)."""
    clear_grids(plot_item)
    plot_item.showGrid(x=False, y=False)

    minor = pg.GridItem(pen=pg.mkPen("#A8D0A8", width=2), textPen=None)
    minor.setTickSpacing(x=[0.04], y=[None])
    plot_item.addItem(minor)

    major = pg.GridItem(pen=pg.mkPen("#60A060", width=2), textPen=None)
    major.setTickSpacing(x=[0.20], y=[None])
    plot_item.addItem(major)


def setup_scg_grid(plot_item):
    """Apply an SCG-style grid (blue-gray tones) with fixed y-spacing.

    Default y-range is ±0.2 g with 10 divisions:
      - Minor y-spacing = 0.04 g  (= 1 square)
      - Major y-spacing = 0.20 g  (= 5 squares)
    Grid x-spacing in seconds:
      - Minor x-spacing = 0.04 s
      - Major x-spacing = 0.20 s
    """
    clear_grids(plot_item)
    plot_item.showGrid(x=False, y=False)

    minor = pg.GridItem(pen=pg.mkPen("#8898B0", width=2), textPen=None)
    minor.setTickSpacing(x=[0.04], y=[0.04])
    plot_item.addItem(minor)

    major = pg.GridItem(pen=pg.mkPen("#506880", width=2), textPen=None)
    major.setTickSpacing(x=[0.20], y=[0.20])
    plot_item.addItem(major)


def _auto_y_spacing(plot_item, data, target_minor_divs=12):
    """Auto-configure y-tick spacing so the grid roughly matches the data range.

    Note: ECG grids have their own fixed spacing and should not be passed here.
    """
    if len(data) == 0:
        return
    drange = float(np.ptp(data))
    if drange < 1e-12:
        return
    raw_step = drange / target_minor_divs
    # Round to a "nice" number
    order = 10 ** np.floor(np.log10(raw_step))
    raw_step /= order
    if raw_step < 1.5:
        nice_step = 1.0
    elif raw_step < 3.5:
        nice_step = 2.0
    elif raw_step < 7.5:
        nice_step = 5.0
    else:
        nice_step = 10.0
    minor_step = nice_step * order
    major_step = minor_step * 5

    # Replace y-spacing on the existing GridItems
    for item in plot_item.items:
        if isinstance(item, pg.GridItem):
            xs, ys = item.opts['tickSpacing']
            new_ys = list(ys)
            for i in range(len(new_ys)):
                new_ys[i] = major_step if i >= len(new_ys) // 2 else minor_step
            item.setTickSpacing(x=xs, y=new_ys)
class HVDNetInferenceWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("HVDNet Inference — 3-class (AS / MR / Normal)")
        self.resize(1400, 900)

        self.model = None
        self.model_meta = None
        self.patient_data = None
        self.inference_result = None
        self.worker = None
        self.device = get_best_torch_device()
        self.labels_lookup = {}
        self._patient_list_cache = []
        self._attention_segment_idx = 0
        self._attention_view_mode = 0  # 0=Whole Signal, 1=Segment Heatmap

        self._build_ui()
        self._connect_signals()
        self.log(f"HVDNet Inference ready.  Device: {self.device}")
        self._update_controls()

    # ── UI Build ────────────────────────────────────────────────────────────

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        layout = QHBoxLayout(root)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        sidebar_scroll = QScrollArea()
        sidebar_scroll.setWidgetResizable(True)
        sidebar = QWidget()
        self.side = QVBoxLayout(sidebar)
        self.side.setSpacing(12)
        self.side.setContentsMargins(8, 8, 8, 8)
        sidebar_scroll.setWidget(sidebar)
        sidebar_scroll.setMinimumWidth(320)
        sidebar_scroll.setMaximumWidth(420)
        layout.addWidget(sidebar_scroll)

        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, stretch=1)
        self._build_sidebar()
        self._build_tabs()

    def _build_sidebar(self):
        # ── Model ───────────────────────────────────────────────────────────
        g = QGroupBox("MODEL")
        gl = QVBoxLayout(g)
        self.model_path = QLineEdit(); self.model_path.setPlaceholderText("Path to .pt model...")
        br = QHBoxLayout(); br.addWidget(self.model_path); b = QPushButton("Browse"); br.addWidget(b); self.browse_model_btn = b
        gl.addLayout(br)
        self.load_model_btn = QPushButton("Load Model"); gl.addWidget(self.load_model_btn)
        self.model_info = QLabel("No model loaded")
        self.model_info.setWordWrap(True)
        self.model_info.setStyleSheet(f"color:{TEXT_DIM};font-size:10px;padding:6px;background:{BG_PANEL};border-radius:3px;")
        gl.addWidget(self.model_info)
        self.side.addWidget(g)

        # ── Data Source ─────────────────────────────────────────────────────
        g2 = QGroupBox("DATA SOURCE")
        g2l = QVBoxLayout(g2)
        self.source_combo = QComboBox()
        self.source_combo.addItems(["Dataset 1 (Cleaned) — Data/", "Dataset 2 (Segmented) — Subject_Data_Segmented/"])
        g2l.addWidget(self.source_combo)

        self.data_dir_edit = QLineEdit(resolve_path("Data"))
        browse_data = QPushButton("Browse...")
        dr = QHBoxLayout(); dr.addWidget(self.data_dir_edit); dr.addWidget(browse_data)
        self.browse_data_btn = browse_data
        g2l.addWidget(QLabel("Data directory"))
        g2l.addLayout(dr)

        self.refresh_btn = QPushButton("Refresh Patient List")
        g2l.addWidget(self.refresh_btn)

        self.patient_combo = QComboBox()
        g2l.addWidget(QLabel("Patient"))
        g2l.addWidget(self.patient_combo)
        self.patient_meta = QLabel("No patient selected")
        self.patient_meta.setWordWrap(True)
        self.patient_meta.setStyleSheet(f"color:{TEXT_DIM};font-size:10px;padding:6px;background:{BG_PANEL};border-radius:3px;")
        g2l.addWidget(self.patient_meta)

        self.gt_label = QLabel("")
        self.gt_label.setWordWrap(True)
        self.gt_label.setStyleSheet(f"color:{ACCENT2};font-size:10px;font-weight:bold;")
        g2l.addWidget(self.gt_label)

        self.side.addWidget(g2)

        # ── Inference ───────────────────────────────────────────────────────
        g3 = QGroupBox("INFERENCE")
        g3l = QVBoxLayout(g3)
        self.run_btn = QPushButton("Run Inference"); g3l.addWidget(self.run_btn)
        self.progress = QProgressBar(); g3l.addWidget(self.progress)
        self.status = QLabel("Ready"); self.status.setStyleSheet(f"color:{TEXT_DIM};font-size:10px;"); g3l.addWidget(self.status)
        self.side.addWidget(g3)

        # ── Results Card ────────────────────────────────────────────────────
        card = QFrame(); card.setObjectName("card")
        cl = QVBoxLayout(card); cl.setContentsMargins(14, 10, 14, 10)
        t = QLabel("PREDICTION"); t.setObjectName("pred_label"); cl.addWidget(t, alignment=Qt.AlignCenter)
        self.pred_label = QLabel("--"); self.pred_label.setObjectName("pred_value"); self.pred_label.setAlignment(Qt.AlignCenter); cl.addWidget(self.pred_label)
        self.conf_label = QLabel(""); self.conf_label.setAlignment(Qt.AlignCenter); self.conf_label.setStyleSheet(f"color:{TEXT_DIM};font-size:12px;font-weight:bold;"); cl.addWidget(self.conf_label)
        self.probs_label = QLabel(""); self.probs_label.setWordWrap(True); self.probs_label.setStyleSheet(f"color:{TEXT};font-size:10px;padding:6px;background:{BG_PANEL};border-radius:3px;"); cl.addWidget(self.probs_label)
        self.side.addWidget(card)
        self.side.addStretch()

    def _build_tabs(self):
        self.res_tab = QWidget(); self.sig_tab = QWidget(); self.attn_tab = QWidget(); self.log_tab = QWidget()
        self.tabs.addTab(self.res_tab, "Results")
        self.tabs.addTab(self.sig_tab, "Signals")
        self.tabs.addTab(self.attn_tab, "Attention")
        self.tabs.addTab(self.log_tab, "Logs")

        # Results
        rl = QVBoxLayout(self.res_tab)
        rl.setContentsMargins(10, 10, 10, 10)
        self.results_browser = QTextBrowser()
        self.results_browser.setReadOnly(True)
        self.results_browser.setStyleSheet(f"background:{BG_CARD};border:1px solid {BORDER};border-radius:4px;padding:8px;")
        rl.addWidget(self.results_browser)

        # Signals
        sl = QVBoxLayout(self.sig_tab)
        sl.setContentsMargins(10, 10, 10, 10)
        self.gw = pg.GraphicsLayoutWidget()
        self.gw.setBackground(BG_PANEL)
        sl.addWidget(self.gw)

        self.ax = [self.gw.addPlot(row=i, col=0) for i in range(4)]
        labels = ['AccX (g)', 'AccY (g)', 'AccZ (g)', 'PPG (a.u.)']
        for i, p in enumerate(self.ax):
            p.setLabel('left', labels[i])
            p.setClipToView(True)
            setup_scg_grid(p)  # default grid before inference
        self.ax[3].setLabel('bottom', 'Time (s)')
        for i in range(1, 4):
            self.ax[i].setXLink(self.ax[0])

        # Attention
        al = QVBoxLayout(self.attn_tab)
        al.setContentsMargins(10, 10, 10, 10)

        # Attention controls
        attn_controls = QHBoxLayout()
        self.attn_view_combo = QComboBox()
        self.attn_view_combo.addItems(["Whole Signal", "Segment Heatmap"])
        self.attn_view_combo.currentIndexChanged.connect(self._on_attn_view_changed)
        self.attn_prev_btn = QPushButton("< Prev Segment")
        self.attn_prev_btn.clicked.connect(self._on_attn_prev)
        self.attn_next_btn = QPushButton("Next Segment >")
        self.attn_next_btn.clicked.connect(self._on_attn_next)
        self.attn_seg_label = QLabel("Segment: -- / --")
        self.attn_seg_label.setStyleSheet(f"color:{TEXT_DIM};font-size:10px;padding:0 8px;")
        attn_controls.addWidget(QLabel("View:"))
        attn_controls.addWidget(self.attn_view_combo)
        attn_controls.addWidget(self.attn_prev_btn)
        attn_controls.addWidget(self.attn_next_btn)
        attn_controls.addWidget(self.attn_seg_label)
        attn_controls.addStretch()
        al.addLayout(attn_controls)

        self.attn_gw = pg.GraphicsLayoutWidget()
        self.attn_gw.setBackground(BG_PANEL)
        al.addWidget(self.attn_gw)

        self.attn_ax = [self.attn_gw.addPlot(row=i, col=0) for i in range(3)]
        attn_labels = ['AccX (g)', 'AccY (g)', 'AccZ (g)']
        for i, p in enumerate(self.attn_ax):
            p.setLabel('left', attn_labels[i])
            p.setClipToView(True)
            setup_scg_grid(p)
        self.attn_ax[2].setLabel('bottom', 'Time (s)')
        for i in range(1, 3):
            self.attn_ax[i].setXLink(self.attn_ax[0])

        # Logs
        ll = QVBoxLayout(self.log_tab)
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setStyleSheet("background-color:#1e1e1e;color:#00ff00;font-family:monospace;")
        ll.addWidget(self.log_text)

    def _connect_signals(self):
        self.browse_model_btn.clicked.connect(self._browse_model)
        self.load_model_btn.clicked.connect(self._load_model)
        self.browse_data_btn.clicked.connect(self._browse_data_dir)
        self.refresh_btn.clicked.connect(self._refresh_patients)
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        self.patient_combo.currentIndexChanged.connect(self._on_patient_changed)
        self.run_btn.clicked.connect(self._run_inference)

    def _on_attn_view_changed(self, idx):
        self._attention_view_mode = idx
        self._render_attention()

    def _on_attn_prev(self):
        if self.inference_result is None:
            return
        segments = self.inference_result.get('segments', [])
        if self._attention_segment_idx > 0:
            self._attention_segment_idx -= 1
            self._render_attention()

    def _on_attn_next(self):
        if self.inference_result is None:
            return
        segments = self.inference_result.get('segments', [])
        if self._attention_segment_idx < len(segments) - 1:
            self._attention_segment_idx += 1
            self._render_attention()

    # ── Actions ─────────────────────────────────────────────────────────────

    def log(self, msg):
        self.log_text.append(msg)

    def _browse_model(self):
        p, _ = QFileDialog.getOpenFileName(self, "Select Model", "", "PyTorch Model (*.pt *.pth)")
        if p:
            self.model_path.setText(p)

    def _load_model(self):
        path = self.model_path.text().strip()
        if not path or not os.path.exists(path):
            QMessageBox.warning(self, "Error", "Model file not found.")
            return
        try:
            payload = torch.load(path, map_location='cpu', weights_only=False)
            if isinstance(payload, dict) and 'model_state_dict' in payload:
                sd = payload['model_state_dict']
                nc = payload.get('num_classes', 3)
                dval = payload.get('d', 32)
                task = payload.get('task_name', '3-class (AS/MR/N)')
                cnames = payload.get('class_names', None)
            else:
                sd = payload; nc = 3; dval = 32; task = '3-class (AS/MR/N)'; cnames = None

            # Validate state dict keys are compatible with HVDNet
            expected_prefixes = ('scnn_x.', 'scnn_y.', 'scnn_z.', 'lstm_x.', 'lstm_y.', 'lstm_z.', 'classifier.')
            actual_keys = list(sd.keys())
            has_hvdnet_keys = any(k.startswith(expected_prefixes) for k in actual_keys)
            if not has_hvdnet_keys:
                raise RuntimeError(
                    f"The selected file does not appear to be a valid HVDNet checkpoint.\n"
                    f"Found {len(actual_keys)} keys but none match HVDNet architecture "
                    f"(expected keys like 'scnn_x.blocks.0.conv1.weight')."
                )

            # Infer kernel_sizes from state dict shapes
            kernel_sizes = []
            for i in range(3):
                key = f'scnn_x.blocks.{i}.conv1.weight'
                if key in sd:
                    kernel_sizes.append(sd[key].shape[-1])
                else:
                    kernel_sizes.append(15 if i == 0 else 7 if i == 1 else 3)
            kernel_sizes = tuple(kernel_sizes)

            # Fix class_names if length doesn't match num_classes
            if cnames is None or len(cnames) != nc:
                if nc == 3:
                    cnames = CLASS_NAMES_3
                else:
                    cnames = [f"Class {i}" for i in range(nc)]
                    if nc == 5:
                        cnames = ["MS", "MR", "AR", "AS", "TR"]

            model = HVDNet(num_classes=nc, d=dval, kernel_sizes=kernel_sizes)
            model.load_state_dict(sd)
            model.to(self.device)
            model.eval()
            self.model = model
            self.model_meta = {'num_classes': nc, 'd': dval, 'task_name': task, 'class_names': cnames, 'kernel_sizes': kernel_sizes}
            self.model_info.setText(f"Task: {task}\nClasses: {cnames}\nd={dval}  kernel_sizes={kernel_sizes}")
            self.log(f"Model loaded: {path}  |  {task}  |  {cnames}  |  d={dval}  |  kernel_sizes={kernel_sizes}")
        except Exception as e:
            QMessageBox.warning(self, "Error", f"Failed to load model:\n{e}")
            self.log(f"[ERROR] {e}")
        self._update_controls()

    def _browse_data_dir(self):
        p = QFileDialog.getExistingDirectory(self, "Select Data Directory")
        if p:
            self.data_dir_edit.setText(p)
            self._refresh_patients()

    def _on_source_changed(self):
        idx = self.source_combo.currentIndex()
        self.data_dir_edit.setText(
            resolve_path("Data") if idx == 0 else resolve_path("Subject_Data_Segmented")
        )
        self._refresh_patients()

    def _refresh_patients(self):
        is_cleaned = self.source_combo.currentIndex() == 0
        data_dir = resolve_path(self.data_dir_edit.text().strip())

        if not os.path.exists(data_dir):
            self.patient_combo.clear()
            self._patient_list_cache = []
            self.status.setText("Directory not found")
            return

        # Load ground truth for filtering
        if is_cleaned:
            self.labels_lookup = load_ground_truth(data_dir)
        else:
            self.labels_lookup = load_segmented_labels(data_dir)

        # Find patients
        patient_ids = []
        if is_cleaned:
            for f in sorted(glob.glob(os.path.join(data_dir, "Cleaned_*.csv"))):
                pid = os.path.basename(f).replace("Cleaned_", "").replace(".csv", "")
                patient_ids.append(pid)
        else:
            seen = set()
            for f in sorted(glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True)):
                bn = os.path.splitext(os.path.basename(f))[0]
                if not bn.endswith("_meta") and bn not in seen:
                    seen.add(bn)
                    patient_ids.append(bn)

        # Filter to 3-class eligible
        eligible = []
        for pid in patient_ids:
            row = self.labels_lookup.get(pid)
            if row is not None:
                cls = map_to_3class(row)
                if cls is not None:
                    eligible.append((pid, cls))
            else:
                eligible.append((pid, None))

        self._patient_list_cache = eligible
        self.patient_combo.blockSignals(True)
        self.patient_combo.clear()
        label_map = {0: "AS", 1: "MR", 2: "N"}
        for pid, cls in eligible:
            tag = f" [{label_map[cls]}]" if cls is not None else " [?]"
            self.patient_combo.addItem(pid + tag, pid)
        self.patient_combo.blockSignals(False)

        self.log(f"Found {len(eligible)} patients in {data_dir} ({sum(1 for _, c in eligible if c is not None)} labeled)")
        if self.patient_combo.count():
            self.patient_combo.setCurrentIndex(0)
            self._on_patient_changed()
        self._update_controls()

    def _on_patient_changed(self):
        pid = self.patient_combo.currentData()
        if not pid:
            self.patient_meta.setText("No patient selected")
            self.gt_label.setText("")
            return

        row = self.labels_lookup.get(pid)
        if row:
            cls = map_to_3class(row)
            label_map = {0: "AS-only", 1: "MR-only", 2: "Normal"}
            if cls is not None:
                self.gt_label.setText(f"Ground Truth: {label_map[cls]}")
                self.gt_label.setStyleSheet(f"color:{GREEN};font-size:10px;font-weight:bold;")
            else:
                # Show what valves are present
                parts = []
                for col, name in zip(LABEL_COLS, ["MS", "MR", "AR", "AS", "TR"]):
                    if int(row.get(col, 0)) == 1:
                        parts.append(name)
                self.gt_label.setText(f"Ground Truth: {', '.join(parts)} (excluded)")
                self.gt_label.setStyleSheet(f"color:{ACCENT2};font-size:10px;font-weight:bold;")
        else:
            self.gt_label.setText("No ground truth label found")
            self.gt_label.setStyleSheet(f"color:{AMBER};font-size:10px;")

        # Show metadata from source
        is_cleaned = self.source_combo.currentIndex() == 0
        data_dir = self.data_dir_edit.text().strip()
        text = f"Source: {'Cleaned' if is_cleaned else 'Segmented'}\n"
        if row:
            text += f"Labels: MS={row.get('Moderate or greater MS',0)} MR={row.get('Moderate or greater MR',0)} AR={row.get('Moderate or greater AR',0)} AS={row.get('Moderate or greater AS',0)} TR={row.get('Moderate or greater TR',0)}"
        else:
            meta_file = sorted(glob.glob(os.path.join(data_dir, "**", f"{pid}_meta.json"), recursive=True))
            if meta_file:
                with open(meta_file[0]) as f:
                    m = json.load(f)
                text += f"Initials: {m.get('patient_initials','?')}  Age: {m.get('age','?')}  Sex: {m.get('sex','?')}"
                conds = m.get('cardiac_conditions', [])
                text += f"\nConditions: {', '.join(conds) if isinstance(conds,list) else conds}"
            else:
                text += "No metadata file"
        self.patient_meta.setText(text)

    def _run_inference(self):
        if self.model is None:
            QMessageBox.warning(self, "Error", "Load a model first.")
            return
        pid = self.patient_combo.currentData()
        if not pid:
            QMessageBox.warning(self, "Error", "Select a patient first.")
            return

        is_cleaned = self.source_combo.currentIndex() == 0
        data_dir = self.data_dir_edit.text().strip()
        try:
            if is_cleaned:
                patient_data = load_cleaned_patient(pid, data_dir)
            else:
                patient_data = load_segmented_patient(pid, data_dir)
        except Exception as e:
            QMessageBox.warning(self, "Error", f"Failed to load patient data:\n{e}")
            return

        self.patient_data = patient_data
        self.run_btn.setEnabled(False)
        self.progress.setValue(0)
        self.status.setText("Running inference...")
        self.pred_label.setText("--"); self.conf_label.setText(""); self.probs_label.setText("")

        self.worker = InferenceWorker(self.model, patient_data, self.device)
        self.worker.log_sig.connect(self.log)
        self.worker.progress.connect(self.progress.setValue)
        self.worker.finished.connect(self._on_finished)
        self.worker.error_sig.connect(self._on_error)
        self.worker.start()

    def _on_finished(self, result):
        self.inference_result = result
        # Clear cached attention data so it's rebuilt on next render
        for attr in ('_attn_full', '_attn_segments'):
            if hasattr(self, attr):
                delattr(self, attr)
        self._attention_segment_idx = 0

        cnames = self.model_meta['class_names']
        probs = result['mean_probabilities']
        pred = result['prediction']
        ns = result['num_segments']

        conf = probs[pred] * 100
        self.pred_label.setText(cnames[pred])
        self.conf_label.setText(f"{conf:.1f}% confidence  ({ns} segments)")
        parts = [f"{n}: {p * 100:.1f}%" for n, p in zip(cnames, probs)]
        self.probs_label.setText(" | ".join(parts))
        self.status.setText(f"Done — {ns} segments")

        # Refresh GT display
        self._on_patient_changed()
        self._update_results_browser(result)
        self._update_plots(result)
        self._render_attention()
        self._update_controls()

    def _on_error(self, msg):
        self.status.setText("Error"); self.log(f"[ERROR] {msg}"); self._update_controls()

    def _update_results_browser(self, result):
        cnames = self.model_meta['class_names']
        probs = result['mean_probabilities']
        pred = result['prediction']
        ns = result['num_segments']
        all_probs = result['probabilities_all']
        data = result['patient_data']

        # Compare to ground truth
        gt_str = ""
        pid = data.get('patient_id', '')
        row = self.labels_lookup.get(pid)
        if row:
            cls = map_to_3class(row)
            label_map = {0: "AS", 1: "MR", 2: "Normal"}
            if cls is not None:
                match = "✓" if cls == pred else "✗"
                gt_str = f"<tr><td style='padding:6px;font-weight:bold;'>Ground Truth:</td><td>{label_map[cls]} {match}</td></tr>"

        probs_rows = ""
        for n, p in zip(cnames, probs):
            pct = p * 100
            color = GREEN if n == "N" or n == "Normal" else ACCENT
            probs_rows += f"""
            <tr><td style="padding:4px;font-weight:bold;">{n}</td>
            <td style="padding:4px;width:70%;"><div style="background:{BG_PANEL};border-radius:3px;height:18px;width:100%;"><div style="background:{color};border-radius:3px;height:18px;width:{pct}%;"></div></div></td>
            <td style="padding:4px;font-family:monospace;text-align:right;">{pct:.1f}%</td></tr>"""

        # Vote distribution
        votes = np.bincount(result['predicted_classes'], minlength=len(cnames))
        vote_rows = ""
        for n, v in zip(cnames, votes):
            vote_rows += f"<tr><td style='padding:4px;'>{n}</td><td style='padding:4px;font-family:monospace;text-align:right;'>{v}/{ns}</td></tr>"

        html = f"""
        <div style="font-family:sans-serif;padding:10px;">
            <h2 style="color:{ACCENT};">Inference Results</h2>
            <table style="width:100%;border-collapse:collapse;">
                <tr><td style="padding:6px;font-weight:bold;">Patient:</td><td>{data.get('patient_id','')}</td></tr>
                <tr><td style="padding:6px;font-weight:bold;">Dataset:</td><td>{data.get('dataset','')}</td></tr>
                <tr><td style="padding:6px;font-weight:bold;">Segments:</td><td>{ns}</td></tr>
                <tr><td style="padding:6px;font-weight:bold;">Device:</td><td>{self.device}</td></tr>
                {gt_str}
            </table>
            <h3 style="color:{TEXT};">Per-class probabilities</h3>
            <table style="width:100%;border-collapse:collapse;">{probs_rows}</table>
            <h3 style="color:{TEXT};">Segment vote distribution</h3>
            <table style="width:100%;border-collapse:collapse;">{vote_rows}</table>
        </div>"""
        self.results_browser.setHtml(html)

    def _update_plots(self, result):
        filtered = result['filtered_signals']
        data = result['patient_data']
        dataset = data.get('dataset', 'Cleaned')
        # Dataset 1 (Cleaned) → 4th channel is actual ECG
        # Dataset 2 (Segmented) → 4th channel is PPG
        is_ecg = (dataset == 'Cleaned')

        for p in self.ax: p.clear()

        # Rebuild grids for each signal type
        # SCG channels (AccX, AccY, AccZ) use SCG grid
        for i in range(3):
            setup_scg_grid(self.ax[i])

        # 4th channel grid: ECG or PPG style
        if is_ecg:
            setup_ecg_grid(self.ax[3])
        else:
            setup_ppg_grid(self.ax[3])

        # Update 4th channel label: ECG (cleaned) or PPG (segmented) with units
        self.ax[3].setLabel('left', 'ECG (mV)' if is_ecg else 'PPG (a.u.)')

        # Plot filtered (not normalized) signals — y-axis shows actual values
        sig_keys = ['AccX', 'AccY', 'AccZ', 'ECG']
        colors   = [COLORS_SCG[0], COLORS_SCG[1], COLORS_SCG[2], ACCENT2]
        t = np.arange(len(filtered[sig_keys[0]])) / TARGET_FS
        for i, (key, color) in enumerate(zip(sig_keys, colors)):
            vals = filtered[key]
            self.ax[i].plot(t, vals, pen=pg.mkPen(color, width=1.5))

            if i < 3:
                # SCG channels: fixed y-range ±0.2 g
                self.ax[i].setYRange(-0.2, 0.2, padding=0)
            elif not is_ecg:
                # PPG: auto y-spacing
                _auto_y_spacing(self.ax[i], vals)

        # Peak markers on the 4th (ECG/PPG) channel, converted to seconds
        peaks = np.asarray(data['r_peaks_indices'], dtype=int)
        for peak in peaks[:200]:
            self.ax[3].addLine(x=float(peak) / TARGET_FS, pen=pg.mkPen((255, 255, 0, 80), width=1))

        pname = data.get("patient_id", "")
        sig_label = "ECG" if is_ecg else "PPG"
        self.ax[0].setTitle(
            f'<span style="color:{TEXT_DIM};font-size:10px;">'
            f'Patient {pname} — Filtered Signals (1–30 Hz) | 4th ch: {sig_label}'
            f'</span>'
        )
        self.ax[0].setXRange(0, min(10.0, len(filtered[sig_keys[0]]) / TARGET_FS), padding=0.01)
        self.tabs.setCurrentWidget(self.sig_tab)

    # ── Attention helpers ───────────────────────────────────────────────────

    def resize_attention_to_length(self, attention_values, target_len):
        attention_values = np.asarray(attention_values, dtype=float).reshape(-1)
        if target_len <= 0:
            return np.asarray([], dtype=float)
        if len(attention_values) == 0:
            return np.zeros(target_len, dtype=float)
        scale = target_len / max(len(attention_values), 1)
        resized = scipy.ndimage.zoom(attention_values, scale, order=1)
        if len(resized) < target_len:
            resized = np.pad(resized, (0, target_len - len(resized)), mode='edge')
        return resized[:target_len]

    def plot_attention_overlay(self, signal_values, attention_values, plot_item, axis_name, title_prefix, show_grid=False):
        plot_item.clear()
        signal_values = np.asarray(signal_values, dtype=float)
        attention_values = np.asarray(attention_values, dtype=float)
        if len(signal_values) == 0 or len(attention_values) == 0:
            return

        scale = len(signal_values) / max(len(attention_values), 1)
        attn_upsampled = scipy.ndimage.zoom(attention_values, scale, order=1)
        if len(attn_upsampled) < len(signal_values):
            attn_upsampled = np.pad(attn_upsampled, (0, len(signal_values) - len(attn_upsampled)), mode='edge')
        attn_upsampled = attn_upsampled[:len(signal_values)]

        # Fixed y-range ±0.2 g matching the SCG signal grid
        y_min, y_max = -0.2, 0.2
        t_max = len(signal_values) / TARGET_FS
        x = np.arange(len(signal_values), dtype=float) / TARGET_FS

        # Heatmap (z=0) — rectangle in seconds to match the time-based x-axis
        heatmap_data = np.expand_dims(attn_upsampled, axis=1)
        image_item = pg.ImageItem(heatmap_data)
        image_item.setRect(QRectF(0, y_min, t_max, max(y_max - y_min, 1e-6)))
        image_item.setOpacity(0.45)
        cmap = pg.colormap.get('CET-L4')
        image_item.setLookupTable(cmap.getLookupTable())
        image_item.setZValue(0)
        plot_item.addItem(image_item)

        # Grid (z=0.5) — above heatmap, below signal curve
        if show_grid:
            setup_scg_grid(plot_item)
            for item in plot_item.items:
                if isinstance(item, pg.GridItem):
                    item.setZValue(0.5)

        # Signal curve (z=1)
        curve = pg.PlotCurveItem(x, signal_values, pen=pg.mkPen('#d62728', width=2))
        curve.setZValue(1)
        plot_item.addItem(curve)
        plot_item.setTitle(f"{title_prefix} - {axis_name} Axis Attention")
        plot_item.setLabel('left', f'{axis_name} (g)')
        plot_item.setXRange(0, len(signal_values) / TARGET_FS, padding=0)
        plot_item.setYRange(y_min, y_max, padding=0)
        plot_item.setLabel('bottom', 'Time (s)')

    def _build_attention_data(self, result):
        """Build full-signal aggregated attention and per-segment attention data."""
        attns_x, attns_y, attns_z = result['attentions']
        segments = result['segments']
        filtered = result['filtered_signals']
        signal_length = len(filtered['AccX'])

        full_attn_sum = {'X': np.zeros(signal_length, dtype=float),
                         'Y': np.zeros(signal_length, dtype=float),
                         'Z': np.zeros(signal_length, dtype=float)}
        full_attn_cnt = {'X': np.zeros(signal_length, dtype=float),
                         'Y': np.zeros(signal_length, dtype=float),
                         'Z': np.zeros(signal_length, dtype=float)}

        segment_attn_data = []
        for idx, seg in enumerate(segments):
            s, e = int(seg['start_idx']), int(seg['end_idx'])
            seg_len = e - s
            ax = attns_x[idx].squeeze().detach().cpu().numpy()
            ay = attns_y[idx].squeeze().detach().cpu().numpy()
            az = attns_z[idx].squeeze().detach().cpu().numpy()

            for axis_name, attn_arr in [('X', ax), ('Y', ay), ('Z', az)]:
                resized = self.resize_attention_to_length(attn_arr, seg_len)
                full_attn_sum[axis_name][s:e] += resized
                full_attn_cnt[axis_name][s:e] += 1.0

            segment_attn_data.append({
                'segment_idx': idx,
                'start_idx': s, 'end_idx': e,
                'signal_x': filtered['AccX'][s:e],
                'signal_y': filtered['AccY'][s:e],
                'signal_z': filtered['AccZ'][s:e],
                'attention_x': ax,
                'attention_y': ay,
                'attention_z': az,
            })

        full_attn = {}
        for axis in ('X', 'Y', 'Z'):
            full_attn[axis] = np.divide(
                full_attn_sum[axis], full_attn_cnt[axis],
                out=np.zeros_like(full_attn_sum[axis]),
                where=full_attn_cnt[axis] > 0,
            )
        return full_attn, segment_attn_data

    def _render_attention(self):
        result = self.inference_result
        if result is None:
            return

        # Build attention data if not already cached
        if not hasattr(self, '_attn_full') or not hasattr(self, '_attn_segments'):
            self._attn_full, self._attn_segments = self._build_attention_data(result)

        segments = result['segments']
        cnames = self.model_meta['class_names']
        pred = result['prediction']
        ns = len(segments)

        for p in self.attn_ax:
            p.clear()

        if self._attention_view_mode == 0:
            # Whole Signal: aggregated attention overlay on full filtered signals
            filtered = result['filtered_signals']
            title = f"Inference — Whole Signal Attention | Prediction: {cnames[pred]}"
            self.plot_attention_overlay(filtered['AccX'], self._attn_full['X'],
                                        self.attn_ax[0], 'X', title, show_grid=False)
            self.plot_attention_overlay(filtered['AccY'], self._attn_full['Y'],
                                        self.attn_ax[1], 'Y', title, show_grid=False)
            self.plot_attention_overlay(filtered['AccZ'], self._attn_full['Z'],
                                        self.attn_ax[2], 'Z', title, show_grid=False)
            self.attn_seg_label.setText(f"Segment: -- / {ns}")
            self.attn_prev_btn.setEnabled(False)
            self.attn_next_btn.setEnabled(False)
        else:
            # Segment Heatmap: show one segment at a time with visible grid
            idx = min(self._attention_segment_idx, len(self._attn_segments) - 1)
            seg_data = self._attn_segments[idx]
            seg = segments[idx]
            title = f"Inference — Segment {idx + 1}/{ns} | Prediction: {cnames[pred]}"
            self.plot_attention_overlay(seg_data['signal_x'], seg_data['attention_x'],
                                        self.attn_ax[0], 'X', title, show_grid=True)
            self.plot_attention_overlay(seg_data['signal_y'], seg_data['attention_y'],
                                        self.attn_ax[1], 'Y', title, show_grid=True)
            self.plot_attention_overlay(seg_data['signal_z'], seg_data['attention_z'],
                                        self.attn_ax[2], 'Z', title, show_grid=True)
            self.attn_seg_label.setText(f"Segment: {idx + 1} / {ns}")
            self.attn_prev_btn.setEnabled(idx > 0)
            self.attn_next_btn.setEnabled(idx < ns - 1)

        self.tabs.setCurrentWidget(self.attn_tab)

    def _update_controls(self):
        running = self.worker is not None and self.worker.isRunning()
        self.run_btn.setEnabled(self.model is not None and self.patient_combo.currentData() is not None and not running)
        self.run_btn.setText("Running..." if running else "Run Inference")
        self.load_model_btn.setEnabled(bool(self.model_path.text().strip()))
        self.refresh_btn.setEnabled(bool(self.data_dir_edit.text().strip()))
        has_result = self.inference_result is not None
        self.attn_prev_btn.setEnabled(has_result)
        self.attn_next_btn.setEnabled(has_result)
        self.attn_view_combo.setEnabled(has_result)


