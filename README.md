# Shelf Completeness Detection (live)
Implementasi Modul Kelompok 1: kamera -> ROI -> segmentasi -> gap -> Occupancy Rate -> dashboard.

## Instalasi
    python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## Uji cepat tanpa kamera
    python make_test_image.py
    python live.py --source shelf_test.jpg      # config.json sudah berisi ROI + warna latar contoh

## Pemakaian live
    python live.py --source 0                   # webcam; atau URL RTSP / file video
1. Pasang kamera di tripod, tegak lurus rak (Bab 4.2), satu gambar = satu tingkat rak.
2. Tekan `r`, klik 4 sudut tingkat rak (kiri-atas, kanan-atas, kanan-bawah, kiri-bawah), Enter. Isi nama rak + lebar/tinggi fisik (cm).
3. Tekan `b`, tarik kotak pada papan belakang rak yang KOSONG (kalibrasi warna latar). Langkah ini penting.
4. Atur trackbar jika perlu, `m` untuk melihat mask, `l` untuk mencatat riwayat ke scans.db, `s` simpan.

## Dashboard
    streamlit run dashboard.py

## YOLO-seg (pembanding, Bab 6)
Latih model segmentasi kelas `Book` (dataset dari CVAT/Roboflow), lalu:
    python live.py --source 0 --model runs/segment/train/weights/best.pt

## Catatan
- Sistem hanya mendeteksi ruang kosong visual, bukan judul/ISBN/call number (Bab 1.3).
- Tanpa kalibrasi warna latar, punggung buku polos bisa terbaca kosong.
- Ukuran cm akurat hanya bila kamera tegak lurus dan ROI sesuai ukuran fisik.
