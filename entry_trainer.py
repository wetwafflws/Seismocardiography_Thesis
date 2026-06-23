"""Entry point for PyInstaller — uses absolute imports.

Explicitly imports ALL package modules so PyInstaller compiles them.
"""
import sys
import os

# Force PyInstaller to include all DL_Training modules
import DL_Training
import DL_Training.ui
import DL_Training.__main__
import DL_Training.app_config
import DL_Training.data_loader
import DL_Training.hyperparameter_tuning
import DL_Training.model
import DL_Training.split_utils
import DL_Training.timegan
import DL_Training.training
import DL_Training.utils

if getattr(sys, 'frozen', False):
    _meipass = sys._MEIPASS
    if _meipass not in sys.path:
        sys.path.insert(0, _meipass)
else:
    _project_root = os.path.dirname(os.path.abspath(__file__))
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from DL_Training.ui import HVDMainWindow
from PyQt5.QtWidgets import QApplication
from DL_Training.app_config import initialize

app = QApplication(sys.argv)
initialize()

window = HVDMainWindow()
window.show()
sys.exit(app.exec_())
