"""Membuat gambar rak sintetis untuk uji tanpa kamera: python make_test_image.py"""
import cv2, numpy as np, random
random.seed(3); np.random.seed(3)
W, H = 1280, 720
img = np.full((H, W, 3), (200, 205, 210), np.uint8)
x0, x1, y0, y1 = 60, 1220, 200, 520
BG = (170, 200, 215)                                   # papan belakang rak (BGR, krem)
img[y0:y1, x0:x1] = BG
cv2.rectangle(img, (x0 - 15, y1), (x1 + 15, y1 + 20), (120, 140, 150), -1)   # papan rak
gaps = [(430, 580), (900, 990)]                         # area kosong (x awal, x akhir)
x = x0 + 5
while x < x1 - 20:
    for g0, g1 in gaps:
        if g0 <= x < g1:
            x = g1
    w = random.randint(26, 52)
    if x + w > x1 - 5: break
    if any(x < g1 and x + w > g0 for g0, g1 in gaps): x += 5; continue
    h = random.choice([300, 305, 310, 310, 290])
    col = tuple(int(c) for c in np.random.randint(30, 230, 3))
    cv2.rectangle(img, (x, y1 - h), (x + w, y1), col, -1)
    cv2.rectangle(img, (x, y1 - h), (x + w, y1), (30, 30, 30), 1)
    for k in range(random.randint(2, 4)):               # label / ornamen punggung buku
        yy = y1 - h + random.randint(15, h - 40)
        cv2.rectangle(img, (x + 4, yy), (x + w - 4, yy + random.randint(8, 24)), (240, 240, 240), -1)
        cv2.line(img, (x + 6, yy + 4), (x + w - 6, yy + 4), (40, 40, 40), 1)
    x += w + 1
noise = np.random.normal(0, 2.5, img.shape)
img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
cv2.imwrite("shelf_test.jpg", img)
print("OK -> shelf_test.jpg | ROI:", [[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
print("Gap sebenarnya (px):", gaps, "-> kosong ~", sum(b - a for a, b in gaps) / (x1 - x0) * 100, "% lebar rak")
