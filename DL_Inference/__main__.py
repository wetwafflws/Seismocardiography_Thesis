import sys
from PyQt5.QtWidgets import QApplication
from .ui import STYLESHEET, HVDNetInferenceWindow

app = QApplication(sys.argv)
app.setStyleSheet(STYLESHEET)
w = HVDNetInferenceWindow()
w.show()
sys.exit(app.exec_())
