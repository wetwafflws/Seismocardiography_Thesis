import sys
from PyQt5.QtWidgets import QApplication
from .app_config import initialize
from .ui import STYLESHEET, HVDNetInferenceWindow

app = QApplication(sys.argv)
app.setStyleSheet(STYLESHEET)

# Resolve workspace paths; may prompt on first launch
initialize()
w = HVDNetInferenceWindow()
w.show()
sys.exit(app.exec_())
