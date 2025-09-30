import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

def _text_wh(draw: ImageDraw.ImageDraw, s: str, font: ImageFont.FreeTypeFont):
    # คำนวณขนาด (กว้าง×สูง) ของตัวอักษร ด้วยฟอนต์ที่กำหนด

    try:
        l, t, r, b = draw.textbbox((0, 0), s, font=font)  # ขอบสี่เหลี่ยมชิดตัวอักษร
        return (r - l, b - t)
    except AttributeError:
        return draw.textsize(s, font=font)

def ensure_templates(base_dir, font_path, target=28, long_side=23, margin=4, thr=128):
    # สร้างเทมเพลตตัวเลข 0..9 แบบ E-13B แล้ว normalize เป็นภาพ 28×28

    os.makedirs(base_dir, exist_ok=True)

    # วาดด้วยฟอนต์ขนาดใหญ่พอ แล้วค่อย normalize ให้ตรง domain (ลด aliasing)
    font = ImageFont.truetype(font_path, size=48)  # ขนาดใหญ่หน่อยแล้วค่อย normalize

    for d in range(10):
        # ---------------------------------------------------------------------
        # 1) วาดตัวเลขลงแคนวาสใหญ่ (L-mode = เทา, พื้นขาว=255 ตัวเลขดำ=0)
        # ---------------------------------------------------------------------
        W, H = 128, 128
        img = Image.new("L", (W, H), 255)  # พื้นขาว
        drw = ImageDraw.Draw(img)

        # ตำแหน่งวาด: จัดกึ่งกลางแคนวาส
        w, h = _text_wh(drw, str(d), font)
        x = (W - w) // 2
        y = (H - h) // 2
        drw.text((x, y), str(d), font=font, fill=0)  # ตัวเลขดำ

        # ---------------------------------------------------------------------
        # 2) Normalize
        #    2.1) ตัดขอบว่างรอบตัวเลขจากภาพ L (ใช้ thr เป็นเกณฑ์)
        # ---------------------------------------------------------------------
        g = np.array(img)
        ys, xs = np.where(g < thr)  # พิกเซล "ดำกว่า thr" ถือเป็นหมึก
        if ys.size == 0:
            # กรณีพิเศษ: ถ้าไม่มีหมึกเลย ให้ส่งแคนวาสขาว 28×28
            out28 = np.full((target, target), 255, np.uint8)
        else:
            # ครอปเฉพาะบริเวณที่มีตัวเลขจริง ๆ
            y0, y1 = ys.min(), ys.max()
            x0, x1 = xs.min(), xs.max()
            g = g[y0:y1+1, x0:x1+1]

            # -----------------------------------------------------------------
            # 2.2) ย่อ/ขยาย "รักษาสัดส่วน" ให้ด้านยาว = long_side
            # -----------------------------------------------------------------
            h2, w2 = g.shape
            if h2 >= w2:
                new_h = long_side
                new_w = max(1, round(w2 * (long_side / h2)))
            else:
                new_w = long_side
                new_h = max(1, round(h2 * (long_side / w2)))

            # ใช้ PIL resize แบบ bilinear
            g_resz = np.array(Image.fromarray(g).resize((new_w, new_h), Image.BILINEAR))

            # รีไบนารีอีกครั้ง กันพิกเซลเทาเหลือ
            g_resz = np.where(g_resz < thr, 0, 255).astype(np.uint8)

            # -----------------------------------------------------------------
            # 2.3) วางกลางแคนวาส 28×28 พร้อม "margin ขั้นต่ำ" รอบตัวเลข
            # -----------------------------------------------------------------
            canvas = np.full((target, target), 255, np.uint8)

            # หา centroid ของหมึก (ใช้ mean ของพิกเซลดำ)
            yy, xx = np.where(g_resz == 0)
            if yy.size == 0:
                out28 = canvas
            else:
                cy_src, cx_src = yy.mean(), xx.mean()
                cy_dst, cx_dst = target/2.0, target/2.0

                # ระยะเลื่อนเพื่อให้ centroid ตรงกลาง
                y_off = int(round(cy_dst - cy_src))
                x_off = int(round(cx_dst - cx_src))

                # ไม่ให้ชนขอบ
                y_off = max(y_off, margin)
                x_off = max(x_off, margin)
                y_off = min(y_off, target - new_h - margin)
                x_off = min(x_off, target - new_w - margin)

                # วางภาพย่อกลางแคนวาส
                canvas[y_off:y_off+new_h, x_off:x_off+new_w] = g_resz
                out28 = canvas

        # ---------------------------------------------------------------------
        # 3) บันทึกเทมเพลตตัวเลข (tpl_0.png ... tpl_9.png) ใน base_dir
        # ---------------------------------------------------------------------
        Image.fromarray(out28).save(os.path.join(base_dir, f"tpl_{d}.png"))