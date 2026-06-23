import sys
from PyQt5.QtWidgets import QApplication
from .app_config import initialize
from .ui import HVDMainWindow

app = QApplication(sys.argv)

# Resolve workspace paths; may prompt on first launch
initialize()

window = HVDMainWindow()
window.show()
sys.exit(app.exec_())
