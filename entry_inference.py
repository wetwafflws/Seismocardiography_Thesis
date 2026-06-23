"""Entry point for PyInstaller — uses absolute imports.

Explicitly imports ALL package modules so PyInstaller compiles them.
"""
import sys
import os

# Force PyInstaller to include all DL_Inference modules
import DL_Inference
import DL_Inference.ui
import DL_Inference.__main__
import DL_Inference.app_config
import DL_Inference.constants
import DL_Inference.data_loader
import DL_Inference.inference
import DL_Inference.model
import DL_Inference.preprocessing
import DL_Inference.utils

if getattr(sys, 'frozen', False):
    _meipass = sys._MEIPASS
    if _meipass not in sys.path:
        sys.path.insert(0, _meipass)
else:
    _project_root = os.path.dirname(os.path.abspath(__file__))
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from DL_Inference.ui import STYLESHEET, HVDNetInferenceWindow
from DL_Inference.app_config import initialize
from PyQt5.QtWidgets import QApplication

app = QApplication(sys.argv)
app.setStyleSheet(STYLESHEET)
initialize()

w = HVDNetInferenceWindow()
w.show()
sys.exit(app.exec_())
