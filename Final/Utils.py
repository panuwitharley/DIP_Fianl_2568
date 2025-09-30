import numpy as np
from PIL import Image

# ===== Helpers =====
def binarize_0_255(arr, thr=128):
    # แปลงภาพ grayscale,ภาพ 3 แชนเนลให้เป็นบิตแมป 0/255 ตามเกณฑ์ thr
    # - arr: np.ndarray (H,W) หรือ (H,W,3) [uint8]
    # - thr: ค่าตัด (ค่า >= thr จะเป็น 255, ต่ำกว่าเป็น 0)
    # - คืนค่า: อาร์เรย์ uint8 รูปแบบเดียวกับอินพุต (ถ้าเข้า 3 แชนเนล จะคง 3 แชนเนล)
    g = arr if arr.ndim == 2 else arr[...,0]
    bw = np.where(g >= thr, 255, 0).astype(np.uint8)
    if arr.ndim == 3:
        bw = np.repeat(bw[:, :, None], 3, axis=2)
    return bw

def draw_boxes_rgb(arr_rgb, boxes, pad=2, color=0):
    # วาดกรอบสี่เหลี่ยม (เฉพาะเส้นรอบ) ลงบนภาพ RGB/เทา (จะทำซ้ำเป็น 3 แชนเนล)
    # - arr_rgb: np.ndarray (H,W) หรือ (H,W,3) [uint8]; 0=ดำ, 255=ขาว
    # - boxes: ลิสต์ของกรอบ (x0,y0,x1,y1) โดย x1,y1 รวมพิกเซลปลาย
    # - pad: ขยายกรอบออกทุกทิศทาง (พิกเซล)
    # - color: ค่าสีเส้น (0=ดำ, 255=ขาว) ใช้กับทุกแชนเนล
    # - คืนค่า: อาร์เรย์ที่ขีดเส้นกรอบแล้ว (ประเภทเดียวกับอินพุต)
    out = arr_rgb.copy()
    H, W = out.shape[:2]
    for (x0,y0,x1,y1) in boxes:
        x0=max(0,x0-pad); y0=max(0,y0-pad)
        x1=min(W-1,x1+pad); y1=min(H-1,y1+pad)
        # เส้นตั้งซ้าย/ขวา
        out[y0:y1+1, [x0,x1], :] = color
        # เส้นนอนบน/ล่าง
        out[[y0,y1], x0:x1+1, :] = color
    return out

# ===== Normalize ROI -> 28x28 (พื้นขาว/เลขดำ) =====
def to_mnist28(img_rgb, target=28, long_side=23, margin=4, thr=128):
    # แปลง ROI ของตัวเลขให้เป็นภาพ 28×28 แบบ MNIST (พื้นขาว ตัวเลขดำ) ด้วยพารามิเตอร์:
    # กระบวนการ:
    #   1) แปลงเป็นเทา (ที่นี่ใช้ Pillow convert("L") ตามโค้ดเดิม)
    #   2) หากภาพกลับสี (ตัวเลขขาวบนพื้นดำ) ให้กลับเป็นพื้นขาว ตัวเลขดำ
    #   3) หาพิกัดพิกเซลดำ (< thr) เพื่อครอปขอบว่าง
    #   4) ย่อ/ขยายแบบ bilinear เพื่อให้ด้านยาว = long_side
    #   5) รีไบนารีกันพิกเซลเทา แล้ววางกึ่งกลางลงบน canvas 28×28 โดยคง margin ขั้นต่ำ
    # ผลลัพธ์: np.ndarray (28,28) uint8; 0=ดำ, 255=ขาว

    if isinstance(img_rgb, Image.Image):
        g = np.array(img_rgb.convert("L"))
    else:
        g = img_rgb if img_rgb.ndim == 2 else img_rgb[...,0]

    # ให้พื้นขาว ตัวเลขดำ (ถ้าค่าเฉลี่ยมืด แปลว่าอาจเป็นพื้นดำ → กลับสี)
    if g.mean() < 128:
        g = 255 - g

    # ครอปเฉพาะส่วนที่เป็นหมึก (g < thr)
    bw = (g < thr)
    ys, xs = np.where(bw)
    if ys.size == 0:
        return np.full((target, target), 255, np.uint8)

    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()
    g = g[y0:y1+1, x0:x1+1]

    # คำนวณขนาดใหม่ โดยรักษาสัดส่วนและตั้งด้านยาว = long_side
    h, w = g.shape
    if h >= w:
        new_h = long_side
        new_w = max(1, round(w * (long_side / h)))
    else:
        new_w = long_side
        new_h = max(1, round(h * (long_side / w)))

    # ย่อ/ขยาย bilinear แล้วรีไบนารีกันเทา
    g_resz = np.array(Image.fromarray(g).resize((new_w, new_h), Image.BILINEAR))
    g_resz = np.where(g_resz < thr, 0, 255).astype(np.uint8)

    # วางกลางแคนวาส 28×28 พร้อม margin ขั้นต่ำ
    canvas = np.full((target, target), 255, np.uint8)
    yy, xx = np.where(g_resz == 0)
    if yy.size == 0:
        return canvas

    # centroid ของหมึก → จัดกึ่งกลาง
    cy_src, cx_src = yy.mean(), xx.mean()
    cy_dst = target / 2.0
    cx_dst = target / 2.0
    y_off = int(round(cy_dst - cy_src))
    x_off = int(round(cx_dst - cx_src))

    # กันชนขอบ และไม่ให้เกินขนาด canvas
    y_off = max(y_off, margin)
    x_off = max(x_off, margin)
    y_off = min(y_off, target - new_h - margin)
    x_off = min(x_off, target - new_w - margin)

    canvas[y_off:y_off+new_h, x_off:x_off+new_w] = g_resz
    return canvas

# ===== Scores =====
def to_bool(a28, thr=128):
    #คืนค่าแมสก์บูลีนของภาพ 28×28:
    if a28.ndim == 3:
        a28 = a28[...,0]
    return (a28 < thr)

def dice_score(a28, b28, thr=128):
    #วัดความซ้อนทับของรูปร่าง (symmetric)
    A = to_bool(a28, thr); B = to_bool(b28, thr)
    inter = np.logical_and(A,B).sum()
    return (2.0*inter) / (A.sum()+B.sum()+1e-9)

def jaccard_score(a28, b28, thr=128):
    A = to_bool(a28, thr); B = to_bool(b28, thr)
    inter = np.logical_and(A,B).sum()
    union = np.logical_or(A,B).sum()
    return inter / (union + 1e-9)