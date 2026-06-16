from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPushButton, QSpinBox, QTabWidget, QTextEdit,
    QVBoxLayout, QWidget,
)

from .styling import META_SUFFIX, DEFAULT_SEARCH_DIR, PPG_SAMPLE_RATE, VALVE_CONDITIONS
from .data_loader import _generate_metadata_html, _get_csv_duration, _read_metadata_for_csv


class SubjectDialog(QDialog):
    def __init__(self, parent=None, existing: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle("Subject Information")
        self.setMinimumWidth(420)
        self.setModal(True)
        self._build_ui(existing or {})

    def _build_ui(self, d: dict):
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(20, 20, 20, 20)

        hdr = QLabel("SUBJECT INFORMATION")
        hdr.setObjectName("section_title")
        layout.addWidget(hdr)

        sep = QFrame(); sep.setObjectName("separator")
        layout.addWidget(sep)

        form = QFormLayout()
        form.setSpacing(8)
        form.setLabelAlignment(Qt.AlignRight)

        self._initials = QLineEdit(d.get('initials', ''))
        self._initials.setPlaceholderText("e.g.  AB")
        self._initials.setMaxLength(4)
        rx = QRegExp("[A-Za-z]{2,4}")
        self._initials.setValidator(QRegExpValidator(rx, self))
        self._initials.textChanged.connect(self._validate)
        form.addRow("Initials *", self._initials)

        self._age = QSpinBox()
        self._age.setRange(1, 120)
        self._age.setValue(int(d.get('age', 40)))
        form.addRow("Age (yrs) *", self._age)

        self._sex = QComboBox()
        self._sex.addItems(["Male", "Female", "Other / Not specified"])
        if d.get('sex') in ["Male", "Female", "Other / Not specified"]:
            self._sex.setCurrentText(d['sex'])
        form.addRow("Sex", self._sex)

        self._weight = QDoubleSpinBox()
        self._weight.setRange(1.0, 300.0)
        self._weight.setDecimals(1)
        self._weight.setSuffix(" kg")
        self._weight.setValue(float(d.get('weight_kg', 70.0)))
        self._weight.valueChanged.connect(self._update_bmi)
        form.addRow("Weight *", self._weight)

        self._height = QDoubleSpinBox()
        self._height.setRange(50.0, 250.0)
        self._height.setDecimals(1)
        self._height.setSuffix(" cm")
        self._height.setValue(float(d.get('height_cm', 170.0)))
        self._height.valueChanged.connect(self._update_bmi)
        form.addRow("Height *", self._height)

        self._bmi_lbl = QLabel()
        self._bmi_lbl.setObjectName("stat_value")
        self._bmi_lbl.setStyleSheet(f"color:{ACCENT};font-size:14px;font-weight:bold;")
        form.addRow("BMI", self._bmi_lbl)

        layout.addLayout(form)

        cond_group = QGroupBox("CARDIAC CONDITIONS")
        cond_layout = QVBoxLayout(cond_group)
        cond_layout.setSpacing(4)

        self._normal_cb = QCheckBox("Normal (no known valvular disease)")
        self._normal_cb.setChecked(d.get('normal', True))
        self._normal_cb.toggled.connect(self._on_normal_toggled)
        cond_layout.addWidget(self._normal_cb)

        sep2 = QFrame(); sep2.setObjectName("separator")
        cond_layout.addWidget(sep2)

        self._valve_cbs: dict[str, QCheckBox] = {}
        existing_conds = d.get('conditions', [])
        for cond in VALVE_CONDITIONS:
            cb = QCheckBox(cond)
            cb.setChecked(cond in existing_conds)
            cb.toggled.connect(self._on_condition_toggled)
            cond_layout.addWidget(cb)
            self._valve_cbs[cond] = cb

        layout.addWidget(cond_group)

        self._notes = QLineEdit(d.get('notes', ''))
        self._notes.setPlaceholderText("Optional free-text notes")
        layout.addWidget(QLabel("Notes"))
        layout.addWidget(self._notes)

        self._buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        self._buttons.accepted.connect(self._on_accept)
        self._buttons.rejected.connect(self.reject)
        layout.addWidget(self._buttons)

        self._update_bmi()
        self._validate()
        self._on_normal_toggled(self._normal_cb.isChecked())

    def _validate(self):
        ok = len(self._initials.text().strip()) >= 2
        self._buttons.button(QDialogButtonBox.Ok).setEnabled(ok)
        self._initials.setProperty("invalid", not ok)
        self._initials.style().unpolish(self._initials)
        self._initials.style().polish(self._initials)

    def _update_bmi(self):
        h_m = self._height.value() / 100.0
        bmi = self._weight.value() / (h_m * h_m) if h_m > 0 else 0.0
        category = ""
        if   bmi < 18.5: category = "Underweight"
        elif bmi < 25.0: category = "Normal"
        elif bmi < 30.0: category = "Overweight"
        else:            category = "Obese"
        self._bmi_lbl.setText(f"{bmi:.1f}  ({category})")

    def _on_normal_toggled(self, checked: bool):
        for cb in self._valve_cbs.values():
            cb.setEnabled(not checked)
            if checked:
                cb.setChecked(False)

    def _on_condition_toggled(self, checked: bool):
        if checked:
            self._normal_cb.setChecked(False)

    def _on_accept(self):
        if len(self._initials.text().strip()) < 2:
            QMessageBox.warning(self, "Validation", "Please enter at least 2 initials.")
            return
        self.accept()

    def get_metadata(self) -> dict:
        h_m = self._height.value() / 100.0
        bmi = self._weight.value() / (h_m * h_m) if h_m > 0 else 0.0
        conditions = [c for c, cb in self._valve_cbs.items() if cb.isChecked()]
        normal = self._normal_cb.isChecked() or len(conditions) == 0
        return {
            'initials':   self._initials.text().strip().upper(),
            'age':        self._age.value(),
            'sex':        self._sex.currentText(),
            'weight_kg':  round(self._weight.value(), 1),
            'height_cm':  round(self._height.value(), 1),
            'bmi':        round(bmi, 1),
            'normal':     normal,
            'conditions': conditions if not normal else [],
            'notes':      self._notes.text().strip(),
        }


class ExportMlDialog(QDialog):
    def __init__(self, parent=None, patient_id: str = "", existing: dict | None = None):
        super().__init__(parent)
        self._patient_id = patient_id
        self.setWindowTitle("Export for ML")
        self.setMinimumWidth(420)
        self.setModal(True)
        self._build_ui(existing or {})

    def _build_ui(self, d: dict):
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(20, 20, 20, 20)

        hdr = QLabel("EXPORT SUBJECT FOR ML")
        hdr.setObjectName("section_title")
        layout.addWidget(hdr)

        pid = QLabel(f"Patient ID: {self._patient_id}")
        pid.setStyleSheet(f"color:{TEXT_DIM};font-size:10px;")
        layout.addWidget(pid)

        sep = QFrame(); sep.setObjectName("separator")
        layout.addWidget(sep)

        form = QFormLayout()
        form.setSpacing(8)
        form.setLabelAlignment(Qt.AlignRight)

        self._initials = QLineEdit(d.get("patient_initials", ""))
        self._initials.setPlaceholderText("Optional initials")
        self._initials.setMaxLength(6)
        form.addRow("Initials", self._initials)

        self._age = QSpinBox()
        self._age.setRange(0, 120)
        self._age.setValue(int(d.get("age", 0) or 0))
        form.addRow("Age (yrs)", self._age)

        self._sex = QComboBox()
        self._sex.addItems(["", "Male", "Female", "Other / Not specified"])
        existing_sex = d.get("sex", "")
        if existing_sex in ["Male", "Female", "Other / Not specified"]:
            self._sex.setCurrentText(existing_sex)
        form.addRow("Sex", self._sex)

        self._weight = QDoubleSpinBox()
        self._weight.setRange(0.0, 300.0)
        self._weight.setDecimals(1)
        self._weight.setSuffix(" kg")
        self._weight.setValue(float(d.get("weight_kg", 0.0) or 0.0))
        self._weight.valueChanged.connect(self._update_bmi)
        form.addRow("Weight", self._weight)

        self._height = QDoubleSpinBox()
        self._height.setRange(0.0, 250.0)
        self._height.setDecimals(1)
        self._height.setSuffix(" cm")
        self._height.setValue(float(d.get("height_cm", 0.0) or 0.0))
        self._height.valueChanged.connect(self._update_bmi)
        form.addRow("Height", self._height)

        self._bmi_lbl = QLabel()
        self._bmi_lbl.setObjectName("stat_value")
        self._bmi_lbl.setStyleSheet(f"color:{ACCENT};font-size:14px;font-weight:bold;")
        form.addRow("BMI", self._bmi_lbl)

        layout.addLayout(form)

        cond_group = QGroupBox("CARDIAC CONDITIONS")
        cond_layout = QVBoxLayout(cond_group)
        cond_layout.setSpacing(4)

        self._normal_cb = QCheckBox("Normal")
        self._normal_cb.toggled.connect(self._on_normal_toggled)
        cond_layout.addWidget(self._normal_cb)

        sep2 = QFrame(); sep2.setObjectName("separator")
        cond_layout.addWidget(sep2)

        self._cond_cbs: dict[str, QCheckBox] = {}
        for key in ["MS", "MR", "AR", "AS", "TR"]:
            cb = QCheckBox(key)
            cb.toggled.connect(self._on_condition_toggled)
            cond_layout.addWidget(cb)
            self._cond_cbs[key] = cb

        existing_conds = d.get("cardiac_conditions", [])
        if isinstance(existing_conds, str):
            existing_conds = [existing_conds]
        existing_conds = [str(c).strip().upper() for c in existing_conds if c]
        if "NORMAL" in existing_conds or not existing_conds:
            self._normal_cb.setChecked(True)
        else:
            for key, cb in self._cond_cbs.items():
                cb.setChecked(key in existing_conds)

        layout.addWidget(cond_group)

        self._notes = QLineEdit(d.get("notes", ""))
        self._notes.setPlaceholderText("Optional notes")
        layout.addWidget(QLabel("Notes"))
        layout.addWidget(self._notes)

        self._buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        layout.addWidget(self._buttons)

        self._update_bmi()
        self._on_normal_toggled(self._normal_cb.isChecked())

    def _update_bmi(self):
        h_cm = self._height.value()
        h_m = h_cm / 100.0 if h_cm > 0 else 0.0
        bmi = self._weight.value() / (h_m * h_m) if h_m > 0 else 0.0
        self._bmi_lbl.setText(f"{bmi:.1f}" if bmi > 0 else "-")

    def _on_normal_toggled(self, checked: bool):
        for cb in self._cond_cbs.values():
            cb.setEnabled(not checked)
            if checked:
                cb.setChecked(False)

    def _on_condition_toggled(self, checked: bool):
        if checked:
            self._normal_cb.setChecked(False)

    def get_metadata(self) -> dict:
        h_cm = self._height.value()
        h_m = h_cm / 100.0 if h_cm > 0 else 0.0
        bmi = self._weight.value() / (h_m * h_m) if h_m > 0 else None
        conditions = [k for k, cb in self._cond_cbs.items() if cb.isChecked()]
        if self._normal_cb.isChecked() or not conditions:
            conditions = ["Normal"]

        initials = self._initials.text().strip().upper()
        sex = self._sex.currentText().strip()

        return {
            "patient_initials": initials,
            "age": self._age.value() if self._age.value() > 0 else None,
            "sex": sex if sex else None,
            "weight_kg": round(self._weight.value(), 1) if self._weight.value() > 0 else None,
            "height_cm": round(self._height.value(), 1) if self._height.value() > 0 else None,
            "bmi": round(bmi, 1) if bmi is not None else None,
            "cardiac_conditions": conditions,
            "notes": self._notes.text().strip(),
        }


