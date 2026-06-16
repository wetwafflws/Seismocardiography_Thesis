from __future__ import annotations

import csv
import os
import queue
import serial
import threading

import numpy as np
from PyQt5.QtCore import QObject, QThread, pyqtSignal

from .protocol import parse_packets


# ═══════════════════════════════════════════════════════════════════════════════
# Serial Reader
# ═══════════════════════════════════════════════════════════════════════════════

class SerialReader(QObject):
    error = pyqtSignal(str)

    def __init__(self, port: str, baud: int = 115200):
        super().__init__()
        self.port     = port
        self.baud     = baud
        self._running = False
        self._ser     = None
        self._buf     = bytearray()

        self._lock         = threading.Lock()
        self._scg_accum:   list = []
        self._ppg_accum:   list = []
        self._beat_accum:  list = []
        self._parse_errs:  int  = 0

    def start(self):
        try:
            self._ser = serial.Serial(self.port, self.baud, timeout=0.05)
        except serial.SerialException as e:
            self.error.emit(str(e))
            return
        self._running = True
        self._loop()
        try:
            if self._ser and self._ser.is_open:
                self._ser.close()
        except Exception:
            pass
        self._ser = None

    def stop(self):
        self._running = False

    def _loop(self):
        while self._running:
            try:
                chunk = self._ser.read(512)
            except serial.SerialException as e:
                self.error.emit(str(e))
                break
            except OSError:
                break
            if not chunk:
                continue
            self._buf.extend(chunk)
            scg, ppg, beats, errs = parse_packets(self._buf)
            if scg or ppg or beats or errs:
                with self._lock:
                    self._scg_accum.extend(scg)
                    self._ppg_accum.extend(ppg)
                    self._beat_accum.extend(beats)
                    self._parse_errs += errs
                    if len(self._scg_accum)  > 2048: self._scg_accum  = self._scg_accum[-2048:]
                    if len(self._ppg_accum)  > 1024: self._ppg_accum  = self._ppg_accum[-1024:]
                    if len(self._beat_accum) > 256:  self._beat_accum = self._beat_accum[-256:]

    def drain(self):
        with self._lock:
            if not self._scg_accum and not self._ppg_accum \
                    and not self._beat_accum and not self._parse_errs:
                return None
            result = (self._scg_accum, self._ppg_accum,
                      self._beat_accum, self._parse_errs)
            self._scg_accum  = []
            self._ppg_accum  = []
            self._beat_accum = []
            self._parse_errs = 0
            return result


class ReaderThread(QThread):
    def __init__(self, reader: SerialReader):
        super().__init__()
        self._reader = reader
        self.setPriority(QThread.HighPriority)

    def run(self):
        self._reader.start()

    def stop(self):
        self._reader.stop()
        self.quit()
        if not self.wait(500):
            self.terminate()
            self.wait(500)


# ═══════════════════════════════════════════════════════════════════════════════
# Async CSV writer
# ═══════════════════════════════════════════════════════════════════════════════

_WRITER_STOP = object()

class AsyncCSVWriter:
    def __init__(self, path: str, fieldnames: list, metadata_lines: list):
        self._q = queue.Queue(maxsize=65536)
        self._path = path
        self._fieldnames = fieldnames
        self._metadata_lines = metadata_lines
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def write(self, row: dict):
        try:
            self._q.put_nowait(row)
        except queue.Full:
            pass

    def close(self):
        self._q.put(_WRITER_STOP)
        self._thread.join(timeout=10)

    def _worker(self):
        with open(self._path, 'w', newline='', encoding='utf-8',
                  buffering=65536) as f:
            for line in self._metadata_lines:
                f.write(f"# {line}\n")
            writer = csv.DictWriter(f, fieldnames=self._fieldnames)
            writer.writeheader()
            while True:
                try:
                    item = self._q.get(timeout=0.5)
                except queue.Empty:
                    f.flush()
                    continue
                if item is _WRITER_STOP:
                    f.flush()
                    break
                writer.writerow(item)


# ═══════════════════════════════════════════════════════════════════════════════
# Ring buffer
# ═══════════════════════════════════════════════════════════════════════════════

class RingBuffer:
    def __init__(self, size: int, dtype=np.float32):
        self._buf  = np.zeros(size, dtype=dtype)
        self._size = size
        self._idx  = 0
        self._full = False

    def append(self, value):
        self._buf[self._idx] = value
        self._idx = (self._idx + 1) % self._size
        if self._idx == 0:
            self._full = True

    def extend(self, values):
        for v in values:
            self.append(v)

    def to_array(self, n: int | None = None) -> np.ndarray:
        valid = self._size if self._full else self._idx
        if n is None or n >= valid:
            n = valid
        if n == 0:
            return self._buf[:0].copy()
        start = (self._idx - n) % self._size if self._full else max(0, self._idx - n)
        if start + n <= self._size:
            return self._buf[start:start + n].copy()
        return np.concatenate((self._buf[start:], self._buf[:n - (self._size - start)]))

    @property
    def valid_count(self) -> int:
        return self._size if self._full else self._idx

    def clear(self):
        self._buf[:] = 0
        self._idx  = 0
        self._full = False

