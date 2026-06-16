import sys
from PyQt5.QtWidgets import QApplication
from .ui import HVDMainWindow

app = QApplication(sys.argv)
window = HVDMainWindow()
window.show()
sys.exit(app.exec_())
