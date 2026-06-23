import sys
from PyQt5.QtGui import QColor, QPalette
from PyQt5.QtWidgets import QApplication
import pyqtgraph as pg
from .app_config import initialize
from .styling import BG, TEXT, BG_CARD, BG_PANEL, ACCENT, STYLESHEET
from .ui import RawScgSvmdWindow


def main():
    pg.setConfigOptions(
        antialias=False,
        useOpenGL=False,
        enableExperimental=False,
    )

    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    palette = QPalette()
    palette.setColor(QPalette.Window,          QColor(BG))
    palette.setColor(QPalette.WindowText,      QColor(TEXT))
    palette.setColor(QPalette.Base,            QColor(BG_CARD))
    palette.setColor(QPalette.AlternateBase,   QColor(BG_PANEL))
    palette.setColor(QPalette.Text,            QColor(TEXT))
    palette.setColor(QPalette.Button,          QColor(BG_CARD))
    palette.setColor(QPalette.ButtonText,      QColor(TEXT))
    palette.setColor(QPalette.Highlight,       QColor(ACCENT))
    palette.setColor(QPalette.HighlightedText, QColor(BG))
    app.setPalette(palette)
    app.setStyleSheet(STYLESHEET)

    # Resolve workspace paths; may prompt on first launch
    initialize()

    window = RawScgSvmdWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
