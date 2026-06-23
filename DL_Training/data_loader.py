import json
import os
import glob
import numpy as np
import pandas as pd
from scipy import signal


class HVDNetDataLoader:
    def __init__(self, data_dir="Data"):
        from .app_config import resolve_path
        self.data_dir = resolve_path(data_dir)
        self.saved_peaks_dir = resolve_path("Saved_Peaks")
        self.subject_data_dir = resolve_path("Subject_Data_Segmented")
        self.target_fs = 256  # The paper standardizes to 256 Hz 
        self.label_columns = [
            "Moderate or greater MS",
            "Moderate or greater MR",
            "Moderate or greater AR",
            "Moderate or greater AS",
            "Moderate or greater TR",
        ]
        self.label_to_index = {name: idx for idx, name in enumerate(self.label_columns)}
        # Only AS+MR+Normal classification is supported.
        self.task_class_names = {
            "Task I (AS+MR)": ["AS", "MR", "N"],
        }

    def get_original_fs(self, patient_id):
        """Determine original sampling frequency based on database rules."""
        if patient_id.startswith('UP-'):
            try:
                num = int(patient_id.split('-')[1])
                if 22 <= num <= 30:
                    return 512
            except ValueError:
                pass
        return 256  # Default for CP-01 to CP-70 and UP-01 to UP-21

    def time_to_seconds(self, time_str):
        """Converts HH:MM:SS.ssss to total seconds."""
        h, m, s = time_str.split(':')
        return int(h) * 3600 + int(m) * 60 + float(s)

    def _list_segmented_csv_paths(self):
        pattern = os.path.join(self.subject_data_dir, "**", "*.csv")
        return sorted(glob.glob(pattern, recursive=True))

    def _find_segmented_csv_path(self, patient_id):
        pattern = os.path.join(self.subject_data_dir, "**", f"{patient_id}.csv")
        matches = sorted(glob.glob(pattern, recursive=True))
        return matches[0] if matches else None

    def _find_segmented_meta_path(self, patient_id):
        pattern = os.path.join(self.subject_data_dir, "**", f"{patient_id}_meta.json")
        matches = sorted(glob.glob(pattern, recursive=True))
        return matches[0] if matches else None

    def _find_segmented_ppg_json_path(self, patient_id):
        pattern = os.path.join(self.subject_data_dir, "**", f"{patient_id}-PPG.json")
        matches = sorted(glob.glob(pattern, recursive=True))
        return matches[0] if matches else None

    def load_segmented_metadata(self, patient_id):
        meta_path = self._find_segmented_meta_path(patient_id)
        if meta_path and os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def build_label_row_from_metadata(self, patient_id, meta):
        label_row = {"Patient ID": patient_id}
        for label_name in self.label_columns:
            label_row[label_name] = 0

        conditions = meta.get("cardiac_conditions") or []
        if isinstance(conditions, str):
            conditions = [conditions]

        for condition in conditions:
            if condition is None:
                continue
            normalized = str(condition).strip()
            if not normalized or normalized.lower() == "normal":
                continue
            tokens = set(normalized.upper().replace("-", " ").replace("/", " ").split())
            if "MS" in tokens or ("MITRAL" in tokens and "STENOSIS" in tokens):
                label_row["Moderate or greater MS"] = 1
            if "MR" in tokens or ("MITRAL" in tokens and "REGURGITATION" in tokens):
                label_row["Moderate or greater MR"] = 1
            if "AR" in tokens or ("AORTIC" in tokens and "REGURGITATION" in tokens):
                label_row["Moderate or greater AR"] = 1
            if "AS" in tokens or ("AORTIC" in tokens and "STENOSIS" in tokens):
                label_row["Moderate or greater AS"] = 1
            if "TR" in tokens or ("TRICUSPID" in tokens and "REGURGITATION" in tokens):
                label_row["Moderate or greater TR"] = 1

        return label_row

    def load_labels_table(self):
        label_lookup = {}
        labels_path = os.path.join(self.data_dir, "ground_truth_labels.csv")
        if os.path.exists(labels_path):
            df_labels = pd.read_csv(labels_path, sep=",")
            df_labels.columns = df_labels.columns.str.strip()
            label_lookup = {row["Patient ID"]: row.to_dict() for _, row in df_labels.iterrows()}
        for csv_path in self._list_segmented_csv_paths():
            patient_id = os.path.splitext(os.path.basename(csv_path))[0]
            meta = self.load_segmented_metadata(patient_id)
            if meta:
                label_lookup[patient_id] = self.build_label_row_from_metadata(patient_id, meta)
        return label_lookup

    def list_available_patients(self, source="All"):
        cleaned_paths = sorted(glob.glob(os.path.join(self.data_dir, "Cleaned_*.csv")))
        cleaned_ids = [
            os.path.basename(path).replace("Cleaned_", "").replace(".csv", "")
            for path in cleaned_paths
        ]
        segmented_ids = [
            os.path.splitext(os.path.basename(path))[0]
            for path in self._list_segmented_csv_paths()
        ]
        
        if source == "Dataset 1 (Cleaned)":
            return sorted(set(cleaned_ids))
        elif source == "Dataset 2 (Segmented)":
            return sorted(set(segmented_ids))
            
        return sorted(set(cleaned_ids + segmented_ids))

    def load_annotation_peaks(self, patient_id, annotation_source, signal_length):
        annotation_source = (annotation_source or "ECG").upper()
        resolved_source = annotation_source

        if annotation_source == "AO":
            json_path = os.path.join(self.saved_peaks_dir, f"{patient_id}_AO_Peaks.json")
            key_name = f"{patient_id}_AO_Peaks"
            peak_plot_axis = 'AccZ'
            peak_label = 'AO-peaks'
        elif annotation_source == "PPG":
            json_path = self._find_segmented_ppg_json_path(patient_id)
            key_name = 'PPG_Peaks'
            peak_plot_axis = 'AccZ'
            peak_label = 'PPG-peaks'
        else:
            json_path = os.path.join(self.data_dir, f"{patient_id}-ECG.json")
            key_name = 'LARA_R_Peaks'
            peak_plot_axis = 'ECG'
            peak_label = 'R-peaks'
            if not os.path.exists(json_path):
                fallback_ppg = self._find_segmented_ppg_json_path(patient_id)
                if fallback_ppg:
                    json_path = fallback_ppg
                    key_name = 'PPG_Peaks'
                    peak_plot_axis = 'AccZ'
                    peak_label = 'PPG-peaks'
                    resolved_source = "PPG"

        try:
            if not json_path:
                raise FileNotFoundError(f"Missing peak JSON for {annotation_source} ({patient_id})")
            with open(json_path, 'r') as f:
                peak_data = json.load(f)

            time_strings = peak_data.get(key_name)
            if time_strings is None:
                if peak_data:
                    time_strings = next(iter(peak_data.values()))
                else:
                    time_strings = []

            peak_seconds = [self.time_to_seconds(ts) for ts in time_strings]
            peak_indices = [int(np.round(sec * self.target_fs)) for sec in peak_seconds]
            peak_indices = [idx for idx in peak_indices if 0 <= idx < signal_length]

            return {
                'peak_indices': peak_indices,
                'peak_source': resolved_source,
                'peak_plot_axis': peak_plot_axis,
                'peak_label': peak_label,
            }
        except Exception as e:
            raise Exception(f"Failed to load {annotation_source} peaks JSON: {str(e)}")

    def load_patient_data(self, patient_id, annotation_source="AUTO"):
        """Loads SCG, ECG, selected peaks annotation, and Ground Truth for a given patient."""
        results = {}
        data_source = None
        
        cleaned_path = os.path.join(self.data_dir, f"Cleaned_{patient_id}.csv")
        if not os.path.exists(cleaned_path):
            cleaned_path = f"{self.data_dir}Cleaned_{patient_id}.csv"

        if os.path.exists(cleaned_path):
            data_source = "cleaned"
            try:
                df_signals = pd.read_csv(cleaned_path, sep=r',')
                original_fs = self.get_original_fs(patient_id)

                scg_x = df_signals['AccX'].values
                scg_y = df_signals['AccY'].values
                scg_z = df_signals['AccZ'].values
                ecg = df_signals['ECG'].values

                if original_fs == 512:
                    new_len = len(scg_x) // 2
                    scg_x = signal.resample(scg_x, new_len)
                    scg_y = signal.resample(scg_y, new_len)
                    scg_z = signal.resample(scg_z, new_len)
                    ecg = signal.resample(ecg, new_len)

                results['signals'] = {
                    'AccX': scg_x,
                    'AccY': scg_y,
                    'AccZ': scg_z,
                    'ECG': ecg
                }
                results['fs'] = self.target_fs
                results['signal_length'] = len(scg_x)
            except Exception as e:
                raise Exception(f"Failed to load signal CSV: {str(e)}")
        else:
            segmented_csv = self._find_segmented_csv_path(patient_id)
            if segmented_csv is None:
                raise FileNotFoundError(
                    f"Missing patient CSV for {patient_id} in {self.data_dir} or {self.subject_data_dir}"
                )
            data_source = "segmented"
            try:
                df_signals = pd.read_csv(segmented_csv, comment="#")
                meta = self.load_segmented_metadata(patient_id)
                original_scg_fs = int(meta.get("sample_rate_scg_hz", self.target_fs))
                # NOTE: The CSV writer interpolates PPG to match the SCG row cadence,
                # so ppg_raw rows are already at original_scg_fs — not at the raw 100 Hz
                # hardware rate. Resample PPG together with SCG when needed.

                scg_mask = df_signals["x_g"].notna()
                scg_x = df_signals.loc[scg_mask, "x_g"].to_numpy(dtype=np.float32)
                scg_y = df_signals.loc[scg_mask, "y_g"].to_numpy(dtype=np.float32)
                scg_z = df_signals.loc[scg_mask, "z_g"].to_numpy(dtype=np.float32)
                ppg_raw = df_signals.loc[scg_mask, "ppg_raw"].to_numpy(dtype=np.float32) if "ppg_raw" in df_signals else None

                if scg_x.size == 0:
                    raise ValueError("No SCG samples found in segmented CSV")

                if ppg_raw is None or ppg_raw.size == 0:
                    ppg_raw = np.zeros_like(scg_x, dtype=np.float32)

                # Resample all channels together when SCG rate differs from target_fs.
                if original_scg_fs != self.target_fs:
                    new_len = int(round(len(scg_x) * self.target_fs / float(original_scg_fs)))
                    scg_x = signal.resample(scg_x, new_len)
                    scg_y = signal.resample(scg_y, new_len)
                    scg_z = signal.resample(scg_z, new_len)
                    ppg_raw = signal.resample(ppg_raw, new_len)

                results['signals'] = {
                    'AccX': scg_x,
                    'AccY': scg_y,
                    'AccZ': scg_z,
                    'ECG': ppg_raw
                }
                results['fs'] = self.target_fs
                results['signal_length'] = len(scg_x)
                results['metadata'] = meta
            except Exception as e:
                raise Exception(f"Failed to load segmented CSV: {str(e)}")

        # 2. Load selected annotation peaks (ECG R-peaks or PPG peaks)
        if annotation_source == "AUTO":
            annotation_source = "ECG" if data_source == "cleaned" else "PPG"
        peak_info = self.load_annotation_peaks(patient_id, annotation_source, results['signal_length'])
        results['r_peaks_indices'] = peak_info['peak_indices']
        results['peak_source'] = peak_info['peak_source']
        results['peak_plot_axis'] = peak_info['peak_plot_axis']
        results['peak_label'] = peak_info['peak_label']

        # 3. Load Ground Truth Labels
        try:
            label_lookup = self.load_labels_table()
            label_dict = label_lookup.get(patient_id)
            if isinstance(label_dict, dict):
                positive_labels = [
                    label_name for label_name in self.label_columns
                    if int(label_dict.get(label_name, 0)) == 1
                ]

                results['labels'] = label_dict
                results['positive_labels'] = positive_labels
                results['label_vector'] = self.label_row_to_multihot(label_dict)
                results['label_index'] = self.map_label_row_to_index(label_dict)
                results['label_name'] = self.index_to_label_name(results['label_index'])
            else:
                results['labels'] = "No labels found for this patient."
                results['positive_labels'] = []
                results['label_vector'] = None
                results['label_index'] = None
                results['label_name'] = None
        except Exception as e:
            raise Exception(f"Failed to load Ground Truth Labels: {str(e)}")

        return results

    def map_label_row_to_index(self, label_row):
        """Map a label row to the first positive valve label for Task I/II compatibility."""
        for label_name in self.label_columns:
            if int(label_row.get(label_name, 0)) == 1:
                return self.label_to_index[label_name]
        return None

    def label_row_to_multihot(self, label_row):
        """Convert the CSV valve annotations into a 5-element multi-hot vector."""
        return np.array([
            float(int(label_row.get(label_name, 0)))
            for label_name in self.label_columns
        ], dtype=np.float32)

    def index_to_label_name(self, label_index):
        if label_index is None:
            return None
        return self.label_columns[label_index]

    def get_task_class_names(self, task_name):
        if task_name not in self.task_class_names:
            raise ValueError(f"Unknown task: {task_name}")
        return self.task_class_names[task_name]

    def map_label_row_to_task_index(self, label_row, task_name):
        """Map raw multi-label valve annotations into task-specific class indices."""
        ms = int(label_row.get("Moderate or greater MS", 0))
        mr = int(label_row.get("Moderate or greater MR", 0))
        ar = int(label_row.get("Moderate or greater AR", 0))
        as_val = int(label_row.get("Moderate or greater AS", 0))
        tr = int(label_row.get("Moderate or greater TR", 0))

        total_positive = ms + mr + ar + as_val + tr

        if task_name == "Task I":
            # Exact classes: AS, MR, MS, AR, N (no co-existing diseases)
            if total_positive == 0:
                return 4  # N
            if tr == 1:
                return None
            if (as_val + mr + ms + ar) != 1:
                return None
            if as_val == 1:
                return 0
            if mr == 1:
                return 1
            if ms == 1:
                return 2
            if ar == 1:
                return 3
            return None

        if task_name == "Task I (MS+AR)":
            # Exact classes: AS, MR, MS+AR, N (no co-existing diseases)
            if total_positive == 0:
                return 3  # N
            if tr == 1:
                return None
            if (as_val + mr + ms + ar) != 1:
                return None
            if as_val == 1:
                return 0
            if mr == 1:
                return 1
            if ms == 1 or ar == 1:
                return 2
            return None

        if task_name == "Task I (AS+MR)":
            # Exact classes: AS, MR, N (no co-existing diseases)
            if total_positive == 0:
                return 2  # N
            if tr == 1 or ms == 1 or ar == 1:
                return None
            if (as_val + mr) != 1:
                return None
            if as_val == 1:
                return 0
            if mr == 1:
                return 1
            return None

        if task_name == "Task II":
            # Exact classes: AS, AS-MR, AS-MS, AS-AR, AS-TR
            if as_val != 1:
                return None
            coexisting_count = mr + ms + ar + tr
            if coexisting_count == 0:
                return 0  # AS
            if coexisting_count == 1:
                if mr == 1:
                    return 1
                if ms == 1:
                    return 2
                if ar == 1:
                    return 3
                if tr == 1:
                    return 4
            return None

        if task_name == "Task III":
            return self.label_row_to_multihot(label_row)

        raise ValueError(f"Unknown task: {task_name}")

