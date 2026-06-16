from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QSizePolicy


class MplCanvas(FigureCanvas):
    def __init__(self, width=8, height=3, dpi=100):
        self.figure = Figure(figsize=(width, height), dpi=dpi)
        super().__init__(self.figure)

    def clear_and_get_axes(self):
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        return ax


class MplPlotWidget(QWidget):
    def __init__(self, title: str = "", width: float = 8.0, height: float = 3.0, dpi: int = 100, sharex=None):
        super().__init__()
        self._title = title
        self._height = height
        self._dpi = dpi
        self.canvas = MplCanvas(width=width, height=height, dpi=dpi)
        self.toolbar = NavigationToolbar(self.canvas, self)
        self._axes = self.canvas.figure.add_subplot(111, sharex=sharex)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMinimumHeight(int(height * dpi) + 110)

        if title:
            self._axes.set_title(title)

    @property
    def axes(self):
        return self._axes

    def clear(self):
        self._axes.cla()
        if self._title:
            self._axes.set_title(self._title)

    def draw(self):
        self.canvas.figure.tight_layout()
        self.canvas.draw_idle()

