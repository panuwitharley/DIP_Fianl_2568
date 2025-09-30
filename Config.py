import os

# === ปรับพาธตามเครื่องคุณ ===
BASE_DIR  = r"C:\Users\Panuw\Desktop\Digital Image Processing\Final\Image"
FONT_PATH = r"C:\Users\Panuw\Desktop\Digital Image Processing\Final\Fonts\micr-encoding.regular.ttf"

SRC_PATH  = os.path.join(BASE_DIR, "FinalDIP67.bmp")
OUT_BIN   = os.path.join(BASE_DIR, "FinalDIP67_GrayMin_localMean.bmp")
OUT_FLAT  = os.path.join(BASE_DIR, "flat.bmp")
OUT_STRIP = os.path.join(BASE_DIR, "strip.bmp")

OUT_CLEAN = {
    "strip1": os.path.join(BASE_DIR, "stripClean1.bmp"),
    "strip2": os.path.join(BASE_DIR, "stripClean2.bmp"),
    "strip3": os.path.join(BASE_DIR, "stripClean3.bmp"),
    "strip4": os.path.join(BASE_DIR, "stripClean4.bmp"),
    "strip5": os.path.join(BASE_DIR, "stripClean5.bmp"),
    "strip6": os.path.join(BASE_DIR, "stripClean6.bmp"),
    "step_bin": os.path.join(BASE_DIR, "binary.bmp"),
    "boxes":    os.path.join(BASE_DIR, "strip_boxes.bmp"),
}

# จุดอ้างอิง (จากงานเดิม)
SRC_CARD = [
    [67, 143],   # TL
    [545, 80],   # TR
    [717, 310],  # BR
    [84, 495],   # BL
]
SRC_STRIP = [
    [1, 255],  # TL
    [799, 255],  # TR
    [799, 365],  # BR
    [1, 365],  # BL
]

# พารามิเตอร์ normalize/matching
NORM_TARGET = 28
NORM_LONG_SIDE = 23
NORM_MARGIN = 4
BIN_THR = 128