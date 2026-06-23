"""Entry point for PyInstaller — uses absolute imports.

This script explicitly imports all modules so PyInstaller's dependency
analyser picks them up and compiles them into the frozen application.
"""
import sys
import os

# Force PyInstaller to see ALL package modules at build time
# (kept even if unused in dev mode — PyInstaller scans imports)
import data_aquisition
import data_aquisition.__main__
import data_aquisition.app_config
import data_aquisition.styling
import data_aquisition.ui
import data_aquisition.analysis
import data_aquisition.data_loader
import data_aquisition.dialogs
import data_aquisition.export
import data_aquisition.hardware
import data_aquisition.metrics
import data_aquisition.processing
import data_aquisition.protocol
import data_aquisition.utils
import data_aquisition.widgets

if getattr(sys, 'frozen', False):
    _meipass = sys._MEIPASS
    if _meipass not in sys.path:
        sys.path.insert(0, _meipass)
else:
    _project_root = os.path.dirname(os.path.abspath(__file__))
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from data_aquisition.__main__ import main
main()
