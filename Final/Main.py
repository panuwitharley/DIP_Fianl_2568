import os
import numpy as np
from Config import (
    BASE_DIR, FONT_PATH,
    SRC_PATH, OUT_BIN, OUT_FLAT, OUT_STRIP, OUT_CLEAN,
    SRC_CARD, SRC_STRIP,
    NORM_TARGET, NORM_LONG_SIDE, NORM_MARGIN, BIN_THR
)
from Preprocess import preprocess_and_extract_digits
from Templates import ensure_templates
from Processing import recognize_digits

# สร้างโฟลเดอร์ปลายทาง (ถ้ายังไม่มี)
os.makedirs(BASE_DIR, exist_ok=True)

# -------------------------------------------------------------------------
# 1) Preprocess:
#    - อ่านภาพจาก SRC_PATH
#    - Rectify การ์ด/warp แถบ MICR
#    - Cleaning (morphology/CCL)
#    - แยกเป็น Digit/Crop/Normalize 28×28 → บันทึก norm_01..png
#    - OUT_* จะเก็บภาพกลางทาง (ช่วยตรวจดีบัก/หลักฐานการประมวลผล)
# -------------------------------------------------------------------------
norm_paths, boxes = preprocess_and_extract_digits(
    SRC_PATH, OUT_BIN, OUT_FLAT, OUT_STRIP, OUT_CLEAN,
    SRC_CARD, SRC_STRIP,
    W=800, Ht=64
)
print(f"ตัดได้ {len(norm_paths)} digit และบันทึก norm_01..norm_{len(norm_paths):02d}.png")

# -------------------------------------------------------------------------
# 2) สร้าง/ยืนยันเทมเพลต E-13B 0–9 ให้สเกล/ระยะขอบตรงกับพารามิเตอร์ normalize
#    - ใช้ FONT_PATH เป็นฟอนต์ MICR
#    - target/long_side/margin/thr ต้องสอดคล้องกับฝั่ง preprocess
# -------------------------------------------------------------------------
ensure_templates(BASE_DIR, FONT_PATH, target=NORM_TARGET, long_side=NORM_LONG_SIDE, margin=NORM_MARGIN, thr=BIN_THR)

# -------------------------------------------------------------------------
# 3) ทำนาย:
#    - เลือกไฟล์ norm_01..norm_06.png จาก BASE_DIR
#    - เรียก recognize_digits เพื่อเทียบกับเทมเพลตและฮิวริสติก
#    - แสดงผลลัพธ์ที่คอนโซล
# -------------------------------------------------------------------------
norm_paths = [os.path.join(BASE_DIR, f"norm_{i:02d}.png") for i in range(1,7)]
pred, topk = recognize_digits(BASE_DIR, n_digits=6, thr=128, show_top3=True)
print("Prediction:", pred)