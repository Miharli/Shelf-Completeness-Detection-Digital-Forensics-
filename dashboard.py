"""
dashboard.py - prototype dashboard (Bab 10) berbasis Streamlit.
Jalankan:  streamlit run dashboard.py
"""
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from shelf_core import (Params, Shelf, ShelfDetector, ScanLogger, bg_from_rect,
                        draw_overlay, load_config)

st.set_page_config(page_title="Shelf Completeness Detection", layout="wide")
st.title("📚 Shelf Completeness Detection")
st.caption("Dashboard pemantauan rak - deteksi ruang kosong & tingkat keterisian (live)")

CFG = "config.json"
base, cfg_shelves = load_config(CFG)
sb = st.sidebar

# ------------------------------ sumber -------------------------------------
sb.header("Sumber gambar")
mode = sb.radio("Mode", ["Kamera / URL live", "File video", "Upload gambar"])
src = None
if mode == "Kamera / URL live":
    src = sb.text_input("Indeks webcam atau URL RTSP/HTTP", "0")
elif mode == "File video":
    src = sb.text_input("Path video", "video.mp4")
else:
    up = sb.file_uploader("Foto rak", type=["jpg", "jpeg", "png"])

# ------------------------------ ROI ----------------------------------------
sb.header("Area rak (ROI)")
use_cfg = sb.checkbox("Pakai ROI dari config.json (dibuat via live.py)", value=bool(cfg_shelves))
if not use_cfg:
    name = sb.text_input("Nama rak", "Rak A-03")
    wcm = sb.number_input("Lebar fisik area (cm)", 10.0, 500.0, 90.0)
    hcm = sb.number_input("Tinggi fisik area (cm)", 10.0, 100.0, 30.0)
    ml, mr = sb.slider("Margin kiri (%)", 0, 40, 5), sb.slider("Margin kanan (%)", 0, 40, 5)
    mt, mb = sb.slider("Margin atas (%)", 0, 60, 25), sb.slider("Margin bawah (%)", 0, 60, 25)

# ------------------------------ parameter ----------------------------------
sb.header("Parameter deteksi")
p = Params(**vars(base))
p.texture_thresh = sb.slider("Ambang tekstur (0 = auto)", 0, 40, base.texture_thresh)
p.bg_tol = sb.slider("Toleransi warna latar", 2, 60, int(base.bg_tol))
p.min_gap_cm = sb.slider("Gap minimum (cm)", 1.0, 15.0, float(base.min_gap_cm))
p.col_empty_ratio = sb.slider("Rasio kolom kosong", 0.5, 1.0, float(base.col_empty_ratio))
p.low_th = sb.slider("Batas 'BANYAK KOSONG' (%)", 10, 95, int(base.low_th))
p.model_path = sb.text_input("Model YOLO-seg (.pt, opsional)", base.model_path)
log_on = sb.checkbox("Catat riwayat ke SQLite", value=False)
log_every = sb.number_input("Interval catat (detik)", 5, 3600, 30)

# kalibrasi warna latar (tanpa klik): ambil dari persegi pada frame
with sb.expander("Kalibrasi warna latar rak kosong"):
    bx = sb.number_input("x", 0, 5000, 0); by = sb.number_input("y", 0, 5000, 0)
    bw = sb.number_input("lebar", 0, 5000, 0); bh = sb.number_input("tinggi", 0, 5000, 0)
    if p.bg_lab is None:
        st.warning("Belum ada warna latar. Tanpa ini punggung buku berwarna polos bisa terbaca kosong. "
                   "Kalibrasi lewat live.py (tombol b) atau isi persegi di atas.")

logger = ScanLogger("scans.db")
col_img, col_stat = st.columns([3, 1])
img_ph, stat_ph = col_img.empty(), col_stat.empty()
gap_ph, hist_ph = st.empty(), st.empty()


def build_shelves(frame):
    if use_cfg:
        return cfg_shelves
    h, w = frame.shape[:2]
    l, r, t, b = w * ml / 100, w * (1 - mr / 100), h * mt / 100, h * (1 - mb / 100)
    return [Shelf(name, [[l, t], [r, t], [r, b], [l, b]], wcm, hcm)]


def show(frame, det):
    det.shelves = build_shelves(frame)
    if bw > 10 and bh > 10 and p.bg_lab is None:
        det.p.bg_lab = bg_from_rect(frame, (bx, by, bw, bh))
    res = det.analyze(frame)
    img_ph.image(cv2.cvtColor(draw_overlay(frame, res), cv2.COLOR_BGR2RGB), use_container_width=True)
    with stat_ph.container():
        for r in res:
            st.subheader(r.shelf.name)
            st.metric("Occupancy Rate", f"{r.occupancy:.0f}%")
            st.metric("Empty Area Rate", f"{r.empty_rate:.0f}%")
            st.metric("Jumlah Gap", r.n_gaps)
            st.metric("Luas ruang kosong", f"{r.empty_area_cm2:,.0f} cm²")
            {"PENUH": st.success, "SEBAGIAN": st.warning, "BANYAK KOSONG": st.error}[r.status](r.status)
    if res:
        gaps = [{"Rak": r.shelf.name, "Posisi (% dari kiri)": g["pos_pct"],
                 "Lebar (cm)": g["width_cm"], "Luas (cm²)": g["area_cm2"]} for r in res for g in r.gaps]
        gap_ph.dataframe(pd.DataFrame(gaps), use_container_width=True) if gaps else gap_ph.info("Tidak ada gap terdeteksi.")
    return res


det = ShelfDetector(p, [])
if mode == "Upload gambar":
    if up is not None:
        frame = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
        res = show(frame, det)
        if log_on:
            [logger.log(r) for r in res]
    else:
        st.info("Unggah foto rak (coba shelf_test.jpg) atau pilih mode kamera.")
else:
    run = sb.toggle("▶ Mulai live", value=False)
    if run:
        cap = cv2.VideoCapture(int(src) if str(src).isdigit() else src)
        last = 0.0
        while run:
            ok, frame = cap.read()
            if not ok:
                st.error("Sumber tidak terbaca."); break
            res = show(frame, det)
            if log_on and time.time() - last >= log_every:
                [logger.log(r) for r in res]; last = time.time()
            time.sleep(0.03)
        cap.release()

rows = logger.history(limit=300)
if rows:
    df = pd.DataFrame(rows, columns=["waktu", "rak", "occupancy", "empty_rate", "n_gaps", "empty_cm2", "status"])
    with hist_ph.container():
        st.subheader("Riwayat pemindaian")
        st.line_chart(df.pivot_table(index="waktu", columns="rak", values="occupancy"))
        st.dataframe(df.iloc[::-1].head(50), use_container_width=True)
