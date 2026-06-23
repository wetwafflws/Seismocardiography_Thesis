from __future__ import annotations

import numpy as np
import pyqtgraph as pg


# ═══════════════════════════════════════════════════════════════════════════════
# Styling & Real-time Constants
# ═══════════════════════════════════════════════════════════════════════════════

WINDOW_SECS     = 5
SAMPLE_RATE     = 256
PPG_SAMPLE_RATE = 100
WINDOW_N        = WINDOW_SECS * SAMPLE_RATE
WINDOW_PPG_N    = WINDOW_SECS * PPG_SAMPLE_RATE
BPM_HISTORY     = 8
MAX_PLOT_POINTS = 1280

BPF_LOW_HZ  = 0.5
BPF_HIGH_HZ = 50.0

ADC_FULL_SCALE      = 65535.0
ADC_ZERO_G          = ADC_FULL_SCALE / 2.0
ADC_VREF            = 3.3
ADXL335_SENS_V_PER_G = 0.3
ADC_COUNTS_PER_G    = (ADXL335_SENS_V_PER_G / ADC_VREF) * ADC_FULL_SCALE
PPG_MAX_COUNTS      = 262143.0

VALVE_CONDITIONS = [
    "Aortic Stenosis",
    "Aortic Regurgitation",
    "Mitral Stenosis",
    "Mitral Regurgitation",
    "Tricuspid Regurgitation",
]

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
LABEL_SCG  = ["X", "Y", "Z"]

FONT_MONO = "'Liberation Mono', 'DejaVu Sans Mono', 'Courier New', monospace"
FONT_UI   = "'Liberation Sans', 'DejaVu Sans', 'Arial', sans-serif"

STYLESHEET = f"""
QMainWindow, QWidget {{
    background-color: {BG};
    color: {TEXT};
    font-family: {FONT_UI};
    font-size: 11px;
}}
QTabWidget::pane {{
    border: 1px solid {BORDER};
    background: {BG_CARD};
}}
QTabBar::tab {{
    background: {BG};
    color: {TEXT_DIM};
    border: 1px solid {BORDER};
    padding: 5px 14px;
    font-size: 10px;
    letter-spacing: 1px;
}}
QTabBar::tab:selected {{
    background: {BG_CARD};
    color: {ACCENT};
    border-bottom: 2px solid {ACCENT};
}}
QGroupBox {{
    border: 1px solid {BORDER};
    border-radius: 4px;
    margin-top: 8px;
    padding-top: 4px;
    font-size: 10px;
    color: {TEXT_DIM};
    letter-spacing: 1px;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 8px;
    color: {TEXT_DIM};
}}
QComboBox {{
    background-color: {BG_INPUT};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 3px;
    padding: 4px 8px;
}}
QComboBox::drop-down {{ border: none; }}
QComboBox QAbstractItemView {{
    background-color: {BG_CARD};
    color: {TEXT};
    selection-background-color: {BORDER};
}}
QLineEdit, QSpinBox, QDoubleSpinBox {{
    background-color: {BG_INPUT};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 3px;
    padding: 4px 6px;
    font-family: {FONT_MONO};
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: {ACCENT};
}}
QLineEdit[invalid="true"] {{
    border-color: {ACCENT2};
}}
QPushButton {{
    background-color: {BG_CARD};
    color: {ACCENT};
    border: 1px solid {ACCENT};
    border-radius: 3px;
    padding: 6px 14px;
    font-weight: bold;
    letter-spacing: 1px;
    font-size: 10px;
}}
QPushButton:hover {{
    background-color: {ACCENT};
    color: {BG};
}}
QPushButton:disabled {{
    color: {MUTED};
    border-color: {MUTED};
}}
QPushButton#stop_btn {{
    color: {ACCENT2};
    border-color: {ACCENT2};
}}
QPushButton#stop_btn:hover {{
    background-color: {ACCENT2};
    color: {BG};
}}
QPushButton#rec_btn {{
    color: {AMBER};
    border-color: {AMBER};
    font-size: 11px;
}}
QPushButton#rec_btn:hover {{
    background-color: {AMBER};
    color: {BG};
}}
QPushButton#rec_btn:disabled {{
    color: {MUTED};
    border-color: {MUTED};
}}
QCheckBox {{
    color: {TEXT};
    spacing: 6px;
}}
QCheckBox::indicator {{
    width: 14px;
    height: 14px;
    border: 1px solid {BORDER};
    border-radius: 2px;
    background: {BG_INPUT};
}}
QCheckBox::indicator:checked {{
    background: {ACCENT};
    border-color: {ACCENT};
}}
QCheckBox:disabled {{ color: {MUTED}; }}
QLabel#stat_value {{
    color: {ACCENT};
    font-size: 26px;
    font-weight: bold;
    font-family: {FONT_MONO};
}}
QLabel#bpm_value {{
    color: {ACCENT2};
    font-size: 40px;
    font-weight: bold;
    font-family: {FONT_MONO};
}}
QLabel#stat_label {{
    color: {TEXT_DIM};
    font-size: 9px;
    letter-spacing: 2px;
}}
QLabel#section_title {{
    color: {ACCENT};
    font-size: 11px;
    font-weight: bold;
    letter-spacing: 3px;
}}
QLabel#status_ok  {{ color: {GREEN};   font-weight: bold; }}
QLabel#status_err {{ color: {ACCENT2}; font-weight: bold; }}
QLabel#status_rec {{ color: {AMBER};   font-weight: bold; }}
QFrame#card {{
    background-color: {BG_CARD};
    border: 1px solid {BORDER};
    border-radius: 4px;
}}
QFrame#separator {{
    background-color: {BORDER};
    max-height: 1px;
}}
QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{
    background: {BG};
    width: 6px;
    border-radius: 3px;
}}
QScrollBar::handle:vertical {{
    background: {MUTED};
    border-radius: 3px;
    min-height: 20px;
}}
"""

REQUIRED_COLS = ["timestamp_ms", "x_g", "y_g", "z_g", "beat_event"]
OPTIONAL_PPG_COL = "ppg_raw"
DEFAULT_SEARCH_DIR = "SUBJECT_Data"
META_SUFFIX = "_meta.json"
ML_EXPORT_DIR = "Subject_Data_Segmented"
ML_TARGET_FS = 256


def get_default_search_dir():
    """Resolve DEFAULT_SEARCH_DIR against the configured workspace root."""
    from .app_config import resolve_path
    return resolve_path(DEFAULT_SEARCH_DIR)


def get_ml_export_dir():
    """Resolve ML_EXPORT_DIR against the configured workspace root."""
    from .app_config import resolve_path
    return resolve_path(ML_EXPORT_DIR)
