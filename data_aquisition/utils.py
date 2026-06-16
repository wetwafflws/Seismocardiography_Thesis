import numpy as np
import pyqtgraph as pg
from .styling import BG_PANEL, TEXT_DIM, BORDER, FONT_UI, ADC_ZERO_G, ADC_COUNTS_PER_G, PPG_MAX_COUNTS


def make_plot_widget(title: str) -> pg.PlotWidget:
    pw = pg.PlotWidget()
    pw.setBackground(BG_PANEL)
    pw.showGrid(x=False, y=True, alpha=0.15)
    pw.getAxis('left').setTextPen(pg.mkPen(TEXT_DIM))
    pw.getAxis('bottom').setTextPen(pg.mkPen(TEXT_DIM))
    pw.getAxis('left').setPen(pg.mkPen(BORDER))
    pw.getAxis('bottom').setPen(pg.mkPen(BORDER))
    pw.setClipToView(True)
    pw.setDownsampling(auto=True, mode="peak")
    pw.setMenuEnabled(False)
    pw.setMouseEnabled(x=False, y=True)
    pw.setTitle(f'<span style="color:{TEXT_DIM};font-size:9px;letter-spacing:2px;font-family:{FONT_UI};font-weight:bold;">{title}</span>')
    return pw


def raw_to_g(raw_int16: int) -> float:
    adc = float(raw_int16 & 0xFFFF)
    return (adc - ADC_ZERO_G) / ADC_COUNTS_PER_G


def ppg_norm(counts: float) -> float:
    return counts / PPG_MAX_COUNTS

