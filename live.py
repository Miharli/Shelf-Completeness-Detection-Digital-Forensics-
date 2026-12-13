"""
live.py - deteksi ruang kosong rak buku SECARA LIVE dari kamera (OpenCV window).

Contoh:
  python live.py --source 0                       # webcam
  python live.py --source rtsp://user:pw@ip/stream # kamera IP / CCTV
  python live.py --source shelf_test.jpg          # uji dengan gambar / video
  python live.py --source 0 --model best.pt       # backend YOLO-seg

Tombol:
  r  tambah ROI rak (klik 4 sudut: kiri-atas, kanan-atas, kanan-bawah, kiri-bawah; Enter=ok, z=undo, Esc=batal)
  b  pilih area papan belakang rak yang KOSONG (kalibrasi warna latar) -> sangat disarankan
  u  hapus ROI terakhir      m  tampilkan mask debug      l  nyalakan/matikan pencatatan SQLite
  s  simpan konfigurasi      q / Esc  keluar
"""
import argparse
import time

import cv2
import numpy as np

from shelf_core import (Shelf, ShelfDetector, ScanLogger, bg_from_rect,
                        draw_overlay, load_config, save_config)

WIN = "Shelf Completeness Detection"


def pick_roi(frame):
    pts = []

    def cb(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append([x, y])

    cv2.setMouseCallback(WIN, cb)
    names = ["kiri-atas", "kanan-atas", "kanan-bawah", "kiri-bawah"]
    while True:
        v = frame.copy()
        for i, p in enumerate(pts):
            cv2.circle(v, tuple(p), 5, (0, 255, 255), -1)
        if len(pts) > 1:
            cv2.polylines(v, [np.int32(pts)], len(pts) == 4, (0, 255, 255), 2)
        msg = f"Klik sudut: {names[len(pts)]}" if len(pts) < 4 else "Enter = simpan ROI, z = undo, Esc = batal"
        cv2.putText(v, msg, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow(WIN, v)
        k = cv2.waitKey(30) & 0xFF
        if k == 27:
            pts = None
            break
        if k == ord("z") and pts:
            pts.pop()
        if k in (13, 10) and len(pts) == 4:
            break
    cv2.setMouseCallback(WIN, lambda *a: None)
    return pts


def ask_float(prompt, default):
    try:
        s = input(f"{prompt} [{default}]: ").strip()
        return float(s) if s else default
    except Exception:
        return default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--model", default="", help="bobot YOLO-seg (.pt); kosong = OpenCV tradisional")
    ap.add_argument("--db", default="scans.db")
    ap.add_argument("--log-interval", type=float, default=30.0, help="detik antar pencatatan")
    args = ap.parse_args()

    params, shelves = load_config(args.config)
    if args.model:
        params.model_path = args.model
    det = ShelfDetector(params, shelves)
    logger = ScanLogger(args.db)
    logging_on, last_log, show_dbg = False, 0.0, False

    src = int(args.source) if args.source.isdigit() else args.source
    static = isinstance(src, str) and src.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
    cap = None if static else cv2.VideoCapture(src)
    static_img = cv2.imread(src) if static else None

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.createTrackbar("Ambang tekstur (0=auto)", WIN, params.texture_thresh, 40, lambda v: None)
    cv2.createTrackbar("Toleransi warna latar", WIN, int(params.bg_tol), 60, lambda v: None)
    prev_status, t_fps, fps = {}, time.time(), 0.0

    while True:
        if static:
            frame = static_img.copy()
        else:
            ok, frame = cap.read()
            if not ok:
                if isinstance(src, str):          # file video: ulang dari awal
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                print("Kamera tidak terbaca."); break

        params.texture_thresh = cv2.getTrackbarPos("Ambang tekstur (0=auto)", WIN)
        params.bg_tol = max(1, cv2.getTrackbarPos("Toleransi warna latar", WIN))
        det.shelves = shelves
        results = det.analyze(frame)
        view = draw_overlay(frame, results)

        # notifikasi saat status rak berubah (Bab 11: notifikasi pemeriksaan rak)
        for r in results:
            if prev_status.get(r.shelf.name) not in (None, r.status) and r.status == "BANYAK KOSONG":
                print(f"[{time.strftime('%H:%M:%S')}] PERINGATAN {r.shelf.name}: keterisian {r.occupancy:.0f}% "
                      f"({r.n_gaps} gap) - perlu diperiksa pustakawan")
            prev_status[r.shelf.name] = r.status
        if logging_on and time.time() - last_log >= args.log_interval:
            for r in results:
                logger.log(r)
            last_log = time.time()

        fps = 0.9 * fps + 0.1 / max(1e-6, time.time() - t_fps); t_fps = time.time()
        hud = (f"FPS {fps:.0f} | {'YOLO' if params.model_path else 'OpenCV'} | "
               f"bg-kalibrasi: {'ya' if params.bg_lab else 'BELUM (tekan b)'} | log: {'ON' if logging_on else 'off'}")
        cv2.putText(view, hud, (10, view.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 3)
        cv2.putText(view, hud, (10, view.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
        if not shelves:
            cv2.putText(view, "Tekan 'r' untuk menandai area rak (ROI)", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
        cv2.imshow(WIN, view)

        if show_dbg and results:
            dbg = [np.vstack([r.warped, cv2.cvtColor(r.empty_mask, cv2.COLOR_GRAY2BGR),
                              cv2.cvtColor(r.gap_mask, cv2.COLOR_GRAY2BGR)]) for r in results[:2]]
            cv2.imshow("debug: warp / area kosong / gap", np.hstack(dbg) if len(dbg) > 1 else dbg[0])

        k = cv2.waitKey(1 if not static else 30) & 0xFF
        if k in (ord("q"), 27):
            break
        elif k == ord("r"):
            pts = pick_roi(frame)
            if pts:
                name = input("Nama rak (mis. A-03 T2): ").strip() or f"Rak-{len(shelves) + 1}"
                w = ask_float("Lebar fisik area ROI (cm)", 90.0)
                h = ask_float("Tinggi fisik area ROI (cm)", 30.0)
                shelves.append(Shelf(name, pts, w, h))
        elif k == ord("u") and shelves:
            shelves.pop()
        elif k == ord("b"):
            r = cv2.selectROI(WIN, frame, showCrosshair=False)
            if r[2] > 3 and r[3] > 3:
                params.bg_lab = bg_from_rect(frame, r)
                print("Warna latar tersimpan:", [round(v, 1) for v in params.bg_lab])
        elif k == ord("m"):
            show_dbg = not show_dbg
            if not show_dbg:
                cv2.destroyWindow("debug: warp / area kosong / gap")
        elif k == ord("l"):
            logging_on = not logging_on
        elif k == ord("s"):
            save_config(args.config, params, shelves)
            print("Konfigurasi disimpan ->", args.config)

    save_config(args.config, params, shelves)
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
