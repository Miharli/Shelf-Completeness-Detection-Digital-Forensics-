"""
shelf_core.py - inti sistem Shelf Completeness Detection (sesuai Modul Kelompok 1).

Alur:  frame -> perspective warp ke ROI -> segmentasi -> morfologi -> kontur
       -> filter & ukur gap -> Occupancy Rate -> overlay.

Dua backend segmentasi:
  1. "traditional": OpenCV (tekstur lokal + opsional warna latar rak)
  2. "yolo"       : Ultralytics YOLO-seg (set Params.model_path ke bobot .pt)

Catatan batas sistem (Bab 1.3): sistem hanya membaca kondisi VISUAL rak
(ada/tidaknya buku), bukan judul/ISBN/call number.
"""
from __future__ import annotations

import json
import sqlite3
import time
from collections import deque
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np

WARP_W, WARP_H = 1000, 250  # ukuran kanvas ROI setelah koreksi perspektif


# --------------------------------------------------------------------------- #
# Konfigurasi
# --------------------------------------------------------------------------- #
@dataclass
class Shelf:
    name: str = "Rak-1"
    roi: list | None = None      # 4 titik [TL, TR, BR, BL] pada koordinat frame
    width_cm: float = 90.0       # lebar fisik area ROI (untuk kalibrasi cm)
    height_cm: float = 30.0      # tinggi fisik area ROI


@dataclass
class Params:
    texture_win: int = 7         # jendela std-dev lokal (px)
    texture_thresh: int = 0      # 0 = otomatis (Otsu, di-clamp)
    bg_lab: list | None = None   # warna latar rak kosong (L,a,b) - opsional tapi disarankan
    bg_tol: float = 14.0         # toleransi jarak warna terhadap latar (naikkan bila pencahayaan tidak merata)
    min_gap_cm: float = 2.5      # gap lebih sempit dari ini diabaikan (Bab 7.3)
    merge_cm: float = 0.5        # celah sempit di antara area kosong digabung (Bab 5.4)
    min_height_ratio: float = 0.6  # gap harus menutupi >= x tinggi tingkat rak
    col_empty_ratio: float = 0.8   # kolom dianggap kosong bila >= x pikselnya kosong
    model_path: str = ""         # isi path .pt untuk backend YOLO
    yolo_conf: float = 0.35
    full_th: float = 85.0        # Occupancy >= ini -> PENUH
    low_th: float = 60.0         # Occupancy <  ini -> BANYAK KOSONG
    smooth_frames: int = 7       # median beberapa frame agar angka stabil


def load_config(path: str | Path):
    p = Path(path)
    d = json.loads(p.read_text()) if p.exists() else {}
    params = Params(**{**asdict(Params()), **d.get("params", {})})
    shelves = [Shelf(**s) for s in d.get("shelves", [])]
    return params, shelves


def save_config(path: str | Path, params: Params, shelves: list[Shelf]):
    Path(path).write_text(json.dumps(
        {"params": asdict(params), "shelves": [asdict(s) for s in shelves]}, indent=2))


def bg_from_rect(frame, rect) -> list:
    """Rata-rata warna Lab dari persegi (x,y,w,h) yang menunjukkan papan belakang rak KOSONG."""
    x, y, w, h = [int(v) for v in rect]
    lab = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2LAB)
    return [float(v) for v in lab.reshape(-1, 3).mean(axis=0)]


# --------------------------------------------------------------------------- #
# Hasil
# --------------------------------------------------------------------------- #
@dataclass
class ShelfResult:
    shelf: Shelf
    occupancy: float        # % (sudah dihaluskan)
    raw_occupancy: float    # % frame ini saja
    empty_rate: float       # %
    n_gaps: int
    gaps: list              # list dict: x,y,w,h (px warp), width_cm, area_cm2, pos_pct
    empty_area_cm2: float
    status: str
    Minv: np.ndarray
    warped: np.ndarray
    empty_mask: np.ndarray
    gap_mask: np.ndarray


# --------------------------------------------------------------------------- #
# Detektor
# --------------------------------------------------------------------------- #
class ShelfDetector:
    def __init__(self, params: Params, shelves: list[Shelf]):
        self.p = params
        self.shelves = shelves
        self._model = None
        self._hist: dict[str, deque] = {}

    # ---- util -------------------------------------------------------------
    def _status(self, occ: float) -> str:
        if occ >= self.p.full_th:
            return "PENUH"
        if occ >= self.p.low_th:
            return "SEBAGIAN"
        return "BANYAK KOSONG"

    @staticmethod
    def _warp(frame, roi):
        src = np.float32(roi)
        dst = np.float32([[0, 0], [WARP_W, 0], [WARP_W, WARP_H], [0, WARP_H]])
        M = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(frame, M, (WARP_W, WARP_H)), np.linalg.inv(M)

    # ---- backend 1: tradisional (OpenCV) ---------------------------------
    def _empty_traditional(self, warped) -> np.ndarray:
        p = self.p
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        f = gray.astype(np.float32)
        k = (p.texture_win, p.texture_win)
        mean = cv2.blur(f, k)
        std = np.sqrt(np.maximum(cv2.blur(f * f, k) - mean * mean, 0))
        gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
        edge = cv2.blur(cv2.magnitude(gx, gy), k) / 8.0
        tex = np.maximum(std, edge)

        if p.texture_thresh > 0:
            t = float(p.texture_thresh)
        else:  # Otsu, di-clamp supaya aman saat rak penuh / kosong total
            t8 = np.clip(tex, 0, 255).astype(np.uint8)
            otsu, _ = cv2.threshold(t8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            t = float(np.clip(otsu, 6, 30))
        empty = tex < t

        if p.bg_lab is not None:  # buang area "polos tapi bukan warna latar" (mis. punggung buku polos)
            lab = cv2.cvtColor(cv2.GaussianBlur(warped, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
            d = lab - np.float32(p.bg_lab)
            dist = np.sqrt((0.4 * d[..., 0]) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)
            empty &= dist < p.bg_tol
        return empty

    # ---- backend 2: YOLO segmentation ------------------------------------
    def _empty_yolo(self, warped) -> np.ndarray:
        if self._model is None:
            from ultralytics import YOLO
            self._model = YOLO(self.p.model_path)
        r = self._model.predict(warped, conf=self.p.yolo_conf, verbose=False)[0]
        book = np.zeros(warped.shape[:2], np.uint8)
        if r.masks is not None:
            names = r.names
            for poly, c in zip(r.masks.xy, r.boxes.cls.tolist()):
                if "gap" in str(names.get(int(c), "")).lower():
                    continue  # hanya kelas Book yang dipakai
                if len(poly) >= 3:
                    cv2.fillPoly(book, [poly.astype(np.int32)], 255)
        return book == 0  # ekstraksi: area rak - area buku (Bab 6.3)

    # ---- gap: morfologi -> kontur -> filter -> ukur ----------------------
    def _extract_gaps(self, empty: np.ndarray, shelf: Shelf):
        p = self.p
        sx = shelf.width_cm / WARP_W
        sy = shelf.height_cm / WARP_H
        m = (empty.astype(np.uint8)) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
        # voting per kolom: gap sejati = kolom setinggi tingkat rak yang (hampir) seluruhnya kosong
        col_empty = (m > 0).mean(axis=0) >= p.col_empty_ratio
        m = np.repeat(col_empty[None, :], WARP_H, axis=0).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
        merge_px = max(1, int(p.merge_cm / sx))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (2 * merge_px + 1, 9)))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_w = p.min_gap_cm / sx
        gaps, gap_mask = [], np.zeros_like(m)
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            if w < min_w or h < p.min_height_ratio * WARP_H:
                continue
            area = float(cv2.contourArea(c))
            if area < 0.7 * w * h:      # gap sejati berbentuk "kotak" padat, bukan bercak
                continue
            cv2.drawContours(gap_mask, [c], -1, 255, -1)
            gaps.append(dict(x=x, y=y, w=w, h=h, area_px=area,
                             width_cm=round(w * sx, 1),
                             area_cm2=round(area * sx * sy, 1),
                             pos_pct=round((x + w / 2) / WARP_W * 100, 1)))
        gaps.sort(key=lambda g: g["x"])
        return gaps, gap_mask

    # ---- API utama --------------------------------------------------------
    def analyze(self, frame) -> list[ShelfResult]:
        out = []
        for shelf in self.shelves:
            if not shelf.roi:
                continue
            warped, Minv = self._warp(frame, shelf.roi)
            empty = self._empty_yolo(warped) if self.p.model_path else self._empty_traditional(warped)
            gaps, gap_mask = self._extract_gaps(empty, shelf)

            empty_px = float(sum(g["area_px"] for g in gaps))
            raw_occ = float(np.clip(100.0 * (1 - empty_px / (WARP_W * WARP_H)), 0, 100))
            h = self._hist.setdefault(shelf.name, deque(maxlen=max(1, self.p.smooth_frames)))
            h.append((raw_occ, len(gaps)))
            occ = float(np.median([a for a, _ in h]))
            n_gaps = int(np.median([b for _, b in h]))
            sx, sy = shelf.width_cm / WARP_W, shelf.height_cm / WARP_H
            out.append(ShelfResult(
                shelf=shelf, occupancy=occ, raw_occupancy=raw_occ, empty_rate=100 - occ,
                n_gaps=n_gaps, gaps=gaps, empty_area_cm2=round(empty_px * sx * sy, 1),
                status=self._status(occ), Minv=Minv, warped=warped,
                empty_mask=(empty.astype(np.uint8) * 255), gap_mask=gap_mask))
        return out


# --------------------------------------------------------------------------- #
# Visualisasi
# --------------------------------------------------------------------------- #
COLORS = {"PENUH": (76, 175, 80), "SEBAGIAN": (0, 165, 255), "BANYAK KOSONG": (60, 60, 230)}


def draw_overlay(frame, results: list[ShelfResult]):
    out = frame.copy()
    layer = frame.copy()
    for r in results:
        for g in r.gaps:
            quad = np.float32([[g["x"], g["y"]], [g["x"] + g["w"], g["y"]],
                               [g["x"] + g["w"], g["y"] + g["h"]], [g["x"], g["y"] + g["h"]]]).reshape(-1, 1, 2)
            q = cv2.perspectiveTransform(quad, r.Minv).astype(np.int32)
            cv2.fillPoly(layer, [q], (0, 190, 255))
    out = cv2.addWeighted(layer, 0.45, out, 0.55, 0)
    for r in results:
        col = COLORS[r.status]
        pts = np.int32(r.shelf.roi)
        cv2.polylines(out, [pts], True, col, 2)
        for g in r.gaps:
            quad = np.float32([[g["x"], g["y"]], [g["x"] + g["w"], g["y"]],
                               [g["x"] + g["w"], g["y"] + g["h"]], [g["x"], g["y"] + g["h"]]]).reshape(-1, 1, 2)
            q = cv2.perspectiveTransform(quad, r.Minv).astype(np.int32)
            cv2.polylines(out, [q], True, (0, 140, 255), 2)
            cv2.putText(out, f"{g['width_cm']:.0f}cm", (q[0, 0, 0] + 4, q[0, 0, 1] + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 90, 200), 2, cv2.LINE_AA)
        label = f"{r.shelf.name}: {r.occupancy:.0f}% terisi | {r.n_gaps} gap | {r.status}"
        x0, y0 = int(pts[:, 0].min()), int(pts[:, 1].min())
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(out, (x0, max(0, y0 - th - 10)), (x0 + tw + 8, max(th + 10, y0)), col, -1)
        cv2.putText(out, label, (x0 + 4, max(th + 4, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return out


# --------------------------------------------------------------------------- #
# Riwayat pemindaian (SQLite) - Bab 2.3 & 10
# --------------------------------------------------------------------------- #
class ScanLogger:
    def __init__(self, path="scans.db"):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.execute("""CREATE TABLE IF NOT EXISTS scans(
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, shelf TEXT,
            occupancy REAL, empty_rate REAL, n_gaps INTEGER,
            empty_area_cm2 REAL, status TEXT)""")
        self.conn.commit()

    def log(self, r: ShelfResult):
        self.conn.execute(
            "INSERT INTO scans(ts,shelf,occupancy,empty_rate,n_gaps,empty_area_cm2,status) VALUES(?,?,?,?,?,?,?)",
            (time.strftime("%Y-%m-%d %H:%M:%S"), r.shelf.name, round(r.occupancy, 1),
             round(r.empty_rate, 1), r.n_gaps, r.empty_area_cm2, r.status))
        self.conn.commit()

    def history(self, shelf: str | None = None, limit: int = 300):
        q = "SELECT ts,shelf,occupancy,empty_rate,n_gaps,empty_area_cm2,status FROM scans"
        args: tuple = ()
        if shelf:
            q += " WHERE shelf=?"
            args = (shelf,)
        q += " ORDER BY id DESC LIMIT ?"
        return self.conn.execute(q, args + (limit,)).fetchall()[::-1]
