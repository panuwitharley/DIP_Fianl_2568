import os
import numpy as np
from PIL import Image
from ImageManager import ImageManager, StructuringElement
from Utils import draw_boxes_rgb, to_mnist28

def preprocess_and_extract_digits(
    SRC_PATH, OUT_BIN, OUT_FLAT, OUT_STRIP, OUT_CLEAN,
    src_card_pts, src_strip_pts,
    W=800, Ht=64
):
    im = ImageManager()

    # -------------------------------------------------------------------------
    # 1) อ่านภาพ → grayscale min → shadeCorrect → local mean threshold
    #    - convertToGrayscaleMin: ใช้ min(R,G,B) ให้ทนพื้น/คราบบางชนิด
    #    - shadeCorrect(k): ลบเงาพื้นหลัง: gray - mean_kxk + 128
    #    - localMeanThreshold(k, offset): adaptive threshold (พื้นขาว=255/หมึก=0)
    #    - OUT_BIN: บันทึกผลลัพธ์หลังขั้นนี้ (ช่วย debug/ตรวจคุณภาพ)
    # -------------------------------------------------------------------------
    im.read(SRC_PATH)
    im.convertToGrayscaleMin()
    im.shadeCorrect(k=31)
    im.localMeanThreshold(k=41, offset=14)
    im.write(OUT_BIN)

    # -------------------------------------------------------------------------
    # 2) Flatten ด้วย homography 4 จุด (TL,TR,BR,BL)
    #    - src_card_pts: จุดบนภาพ
    #    - dst_card: ปลายทาง (800×600)
    #    - OUT_FLAT: หลัง rectify
    # -------------------------------------------------------------------------
    src_card = np.array(src_card_pts, dtype=np.float64)
    dst_card = np.array([
        [0,     0],
        [799,   0],
        [799,   599],
        [0,     599]
        ], dtype=np.float64)
    H1 = im.calculateHomography(src_card, dst_card); im.applyHomography(H1)
    im.write(OUT_FLAT)

    # -------------------------------------------------------------------------
    # 3) Wrap เฉพาะแถบ MICR ไปยังขนาดมาตรฐาน (W×Ht) เพื่อให้ทำงานง่าย/สม่ำเสมอ
    #    - src_strip_pts: สี่มุมของแถบ MICR บนภาพที่ flatten แล้ว
    #    - OUT_STRIP: แถบ MICR (เช่น 800×64) พื้นหลังขาว
    # -------------------------------------------------------------------------
    im.read(OUT_FLAT)
    src_strip = np.array(src_strip_pts, dtype=np.float64)
    dst_strip = np.array([
        [0,     0],
        [W-1,   0],
        [W-1,   Ht-1],
        [0,     Ht-1]
        ], dtype=np.float64)
    H2 = im.calculateHomography(src_strip, dst_strip)
    im.applyHomographySized(H2, out_w=W, out_h=Ht, bg=255)
    im.write(OUT_STRIP)

    # ======================== Cleaning chain =================================
    # -------------------------------------------------------------------------
    # Clean 1: invert + erosion(2x1) + invert
    #   - กลับสีเพื่อให้ erosion ทำงานกับ "ตัวเลข = ขาว"
    #   - erosion ด้วย SE 2×1 ช่วยปัดเศษแนวบาง จากนั้นกลับสีคืน
    # -------------------------------------------------------------------------
    arr = im.get_image(); im.set_image(255-arr)
    se = StructuringElement(2,1,complex(1,1)); se.elements[:,:]=255
    StructuringElement(1,1,complex(0,0)).erosion(se)
    im.set_image(255 - im.get_image())
    im.write(OUT_CLEAN["strip1"])

    # -------------------------------------------------------------------------
    # Clean 2: invert + CCL(min_area) + invert + erosion(3x2)
    #   - กลับสี → หา connected components แล้วเอาเฉพาะก้อน area ≥ 30
    #   - สร้างภาพใหม่ที่มีเฉพาะก้อนที่ได้ → กลับสีคืน
    #   - erosion ด้วย SE 3×2 เพื่อเก็บโครงหลักให้คมขึ้นอีกนิด
    # -------------------------------------------------------------------------
    im.set_image(255 - im.get_image())
    morph = StructuringElement(1,1,complex(0,0))
    labels, stats = morph.connected_components(connectivity=8, min_size=1, colorize=False)
    Hh, Ww = im.get_image().shape[:2]
    keep = np.zeros((Hh, Ww), dtype=bool)
    for s in stats:
        if s['area'] >= 30:
            keep |= (labels == s['label'])
    arr = np.zeros((Hh,Ww,3), np.uint8); arr[keep]=255
    im.set_image(arr); im.set_image(255 - im.get_image())
    se_ex = StructuringElement(3,2,complex(2,2)); se_ex.elements[:,:]=255
    morph.erosion(se_ex)
    im.write(OUT_CLEAN["strip2"])

    # -------------------------------------------------------------------------
    # Clean 3: erosion สองรอบด้วย SE ขนาดใหญ่ขึ้น (3×5) และ (2×2)
    #   - ช่วยลดปุ่มขรุขระ/เศษเล็กที่ยังเหลือ
    # -------------------------------------------------------------------------
    se2 = StructuringElement(3,5,complex(2,2)); se2.elements[:,:]=255
    morph.erosion(se2)
    se3 = StructuringElement(2,2,complex(2,2)); se3.elements[:,:]=255
    morph.erosion(se3)
    im.write(OUT_CLEAN["strip3"])

    # -------------------------------------------------------------------------
    # Clean 4: trim ขอบภาพด้านบน/ล่าง/ซ้าย/ขวา (ปัด noise ชายภาพ)
    # -------------------------------------------------------------------------
    arr = im.get_image().copy()
    arr[:3,:,:] = 255
    arr[60:,:,:] = 255
    arr[:, :3, :]  = 255
    arr[:, -5:, :] = 255
    im.set_image(arr)
    im.write(OUT_CLEAN["strip4"])

    # -------------------------------------------------------------------------
    # Clean 5: erosion 3×3 หนึ่งครั้ง แล้ว dilation 3×3 สามครั้ง
    #   - ทำให้เส้นต่อเนื่องขึ้น (closing-like effect) โดยยังรักษารูปทรงหลัก
    # -------------------------------------------------------------------------
    se4 = StructuringElement(3,3,complex(1,1)); se4.elements[:,:]=255
    morph.erosion(se4); morph.dilation(se4); morph.dilation(se4); morph.dilation(se4)
    im.write(OUT_CLEAN["strip5"])

    # -------------------------------------------------------------------------
    # Clean 6: closing (แนวนอน/แนวตั้ง) → opening (แนวนอน/แนวตั้ง) → opening/closing 3×3
    #         → trim กรอบ 1 พิกเซล (เก็บเส้น/เชื่อมช่องขาดสั้น ๆ แล้วเกลา)
    # -------------------------------------------------------------------------
    se_h = StructuringElement(3,1,complex(1,0)); se_h.elements[:,:]=255
    se_v = StructuringElement(1,3,complex(0,1)); se_v.elements[:,:]=255
    se_3 = StructuringElement(3,3,complex(1,1)); se_3.elements[:,:]=255
    morph.closing(se_h,1); morph.closing(se_v,1)
    morph.opening(se_h,1); morph.opening(se_v,1)
    morph.opening(se_3,1); morph.closing(se_3,1)
    arr = im.get_image().copy()
    m=1; arr[:m,:,:]=255; arr[-m:,:,:]=255; arr[:, :m,:]=255; arr[:, -m:,:]=255
    im.set_image(arr)
    im.write(OUT_CLEAN["strip6"])

    # -------------------------------------------------------------------------
    # (4) Binariaze แบบเดิม แล้ว "กลับสีให้ตัวเลข = 255" เพื่อให้ตรงกับ CCL ภายใน
    #     - step_bin: บันทึกภาพไบนารี (พื้น = 255/หมึ = 0) เพื่อดีบัก
    #     - จากนั้น invert หนึ่งครั้ง ให้ "ตัวเลข = 255" (foreground ตาม CCL)
    # -------------------------------------------------------------------------
    arr = im.get_image()
    arr = np.where(arr[:, :, 0] >= 128, 255, 0).astype(np.uint8)
    arr = np.repeat(arr[:, :, None], 3, axis=2)
    im.set_image(arr)
    # บันทึกเพื่อดีบัก (เหมือนเดิม)
    im.write(OUT_CLEAN["step_bin"])

    # ตัวเลข = 255 เพื่อ CCL (foreground)
    im.set_image(255 - im.get_image())

    # -------------------------------------------------------------------------
    # (5) CCL: หา components ด้วย min_size = 20 แล้วเรียง bbox ซ้าย→ขวา
    # -------------------------------------------------------------------------
    labels, stats = StructuringElement(1, 1, complex(0, 0)).connected_components(
        connectivity=8, min_size=20, colorize=False
    )
    boxes = sorted([s['bbox'] for s in stats], key=lambda b: b[0])

    # -------------------------------------------------------------------------
    # (6) เก็บภาพฐาน "ดำบนขาว" สำหรับครอปจริง และวาดกรอบดีบักบันทึกไว้
    #     - ไม่ set กลับเข้า im เพื่อไม่ให้ pipeline เปลี่ยน
    # -------------------------------------------------------------------------
    arr_fg  = im.get_image()           # ยังเป็นตัวเลข = 255 (foreground)
    base_bw = 255 - arr_fg             # กลับเป็นหมึกดำ (0) บนพื้นขาว (255)
    vis     = draw_boxes_rgb(base_bw.copy(), boxes, pad=2, color=0)
    Image.fromarray(vis).save(OUT_CLEAN["boxes"])

    # -------------------------------------------------------------------------
    # (7) ครอป ROI ของแต่ละหลักจาก base_bw → บันทึก digit_01..bmp
    #     - ใช้ PAD=2 ขยายกรอบเล็กน้อย กันตัดขอบหมึก
    # -------------------------------------------------------------------------
    PAD = 2
    Hh, Ww = base_bw.shape[:2]
    digit_rois = []
    out_dir = os.path.dirname(OUT_STRIP)
    os.makedirs(out_dir, exist_ok=True)

    for i, (x0, y0, x1, y1) in enumerate(boxes, 1):
        x0 = max(0, x0 - PAD); y0 = max(0, y0 - PAD)
        x1 = min(Ww - 1, x1 + PAD); y1 = min(Hh - 1, y1 + PAD)
        roi = base_bw[y0:y1+1, x0:x1+1, :]
        digit_rois.append(roi)
        Image.fromarray(roi).save(os.path.join(out_dir, f"digit_{i:02d}.bmp"))

    print(f"ตัดได้ {len(digit_rois)} digit และบันทึก digit_01..digit_{len(digit_rois):02d}.bmp")

    # -------------------------------------------------------------------------
    # (8) Normalize ROI → 28×28 (MNIST style)

    # -------------------------------------------------------------------------
    norm_paths = []
    for i, roi in enumerate(digit_rois, 1):
        out28 = to_mnist28(roi, target=28, long_side=24, margin=3, thr=128)
        p = os.path.join(out_dir, f"norm_{i:02d}.png")
        Image.fromarray(out28).save(p)
        norm_paths.append(p)

    print(f"บันทึก norm_01..norm_{len(digit_rois):02d}.png เรียบร้อย")
    return norm_paths, boxes