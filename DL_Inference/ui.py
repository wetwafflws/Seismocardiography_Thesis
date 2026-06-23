import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import signal
from PyQt5.QtCore import Qt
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
from .constants import CLASS_NAMES_3, LABEL_COLS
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
        self.res_tab = QWidget(); self.sig_tab = QWidget(); self.log_tab = QWidget()
        self.tabs.addTab(self.res_tab, "Results")
        self.tabs.addTab(self.sig_tab, "Signals")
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
        labels = ['AccX', 'AccY', 'AccZ', 'PPG']
        for i, p in enumerate(self.ax):
            p.setLabel('left', labels[i])
            p.showGrid(x=True, y=True, alpha=0.25)
            p.setClipToView(True)
        self.ax[3].setLabel('bottom', 'Samples')
        for i in range(1, 4):
            self.ax[i].setXLink(self.ax[0])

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
        for p in self.ax: p.clear()
        acc = [filtered['AccX'], filtered['AccY'], filtered['AccZ'], data['signals']['ECG']]
        t = np.arange(len(acc[0]))
        for i, (vals, color) in enumerate(zip(acc, [COLORS_SCG[0], COLORS_SCG[1], COLORS_SCG[2], ACCENT2])):
            self.ax[i].plot(t, vals, pen=pg.mkPen(color, width=1))
        peaks = np.asarray(data['r_peaks_indices'], dtype=int)
        for peak in peaks[:200]:
            self.ax[3].addLine(x=float(peak), pen=pg.mkPen((255, 255, 0, 80), width=1))
        self.ax[0].setTitle(f'<span style="color:{TEXT_DIM};font-size:10px;">Patient {data.get("patient_id","")} — Filtered Signals</span>')
        self.ax[0].setXRange(0, min(2560, len(acc[0])), padding=0.01)
        self.tabs.setCurrentWidget(self.sig_tab)

    def _update_controls(self):
        running = self.worker is not None and self.worker.isRunning()
        self.run_btn.setEnabled(self.model is not None and self.patient_combo.currentData() is not None and not running)
        self.run_btn.setText("Running..." if running else "Run Inference")
        self.load_model_btn.setEnabled(bool(self.model_path.text().strip()))
        self.refresh_btn.setEnabled(bool(self.data_dir_edit.text().strip()))


