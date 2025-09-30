from PIL import Image
import numpy as np

# ===================== MICR / binary helpers (module-level) =====================
# กลุ่ม helper ขนาดเล็กสำหรับงาน MICR/สกอร์ระหว่างรูป 28×28

def to_gray(a):
    # แปลงอินพุตให้เป็นภาพเทา (uint8, 0..255)
    # - ถ้าเป็น PIL.Image: ใช้ convert("L")
    # - ถ้าเป็น ndarray: ถ้า H×W ให้คืนค่าเดิม, ถ้า H×W×C ให้คืนช่องแรก
    if isinstance(a, Image.Image):
        return np.array(a.convert("L"))
    a = np.array(a)
    return a if a.ndim == 2 else a[..., 0]

def to_bool(a, thr=128):
    # คืนบูลีนแมสก์ (True=หมึก/ดำ) โดยถือว่าพิกเซล < thr คือหมึก
    # ใช้กับภาพ 28×28 (หรือภาพเทาทั่วไป) ได้
    return to_gray(a) < thr

def dice_score(a28, b28, thr=128):
    # Dice coefficient ระหว่างภาพสองภาพ (True=หมึก):
    #   Dice = 2|A∩B| / (|A| + |B|)
    # ใช้ประเมินความซ้อนทับของรูปร่าง (สมมาตร)
    A = to_bool(a28, thr); B = to_bool(b28, thr)
    inter = np.logical_and(A, B).sum()
    s = A.sum() + B.sum()
    return (2.0 * inter / s) if s > 0 else 0.0


# =============================== ImageManager ==================================
# คลาสจัดการภาพที่อาศัย state ระดับโมดูล (data,width,height,...) ให้เมธอดย่อยเข้าถึงร่วมกัน

class ImageManager:
    # attributes (เก็บเป็นตัวแปรระดับโมดูลด้วย เพื่อให้เมธอดเดิมทำงานได้)
    width = None
    height = None
    bitDepth = None
    img = None
    data = None
    original = None

    def read(self, fileName):
        global img, data, original, width, height, bitDepth
        img = Image.open(fileName)
        data = np.array(img)
        original = np.copy(data)
        width = data.shape[1]
        height = data.shape[0]

        mode_to_bpp = {
            "1": 1, "L": 8, "P": 8, "RGB": 24, "RGBA": 32, "CMYK": 32,
            "YCbCr": 24, "LAB": 24, "HSV": 24, "I": 32, "F": 32
        }
        bitDepth = mode_to_bpp[img.mode]
        print("Image %s with %s x %s pixels (%s bits per pixel) has been read!"
            % (fileName, width, height, bitDepth))

    def restoreToOriginal(self):
        global data, original
        data = np.copy(original)

    def write(self, fileName):
        global img, data
        img = Image.fromarray(data)
        try:
            img.save(fileName)
        except Exception:
            print("Write file error")
        else:
            print("Image %s has been written!" % (fileName))

    def copyImage(self, fileName):
        global original
        try:
            img_copy = Image.fromarray(original)
            img_copy.save(fileName)
        except Exception as e:
            print("Write file error:", e)
        else:
            print("Image %s has been written!" % fileName)

    def convertToGrayscaleMin(self):
        global data
        gray = np.minimum(np.minimum(data[:, :, 0], data[:, :, 1]), data[:, :, 2]).astype(np.uint8)
        data = np.stack([gray, gray, gray], axis=2)

    def mean_kxk(self, gray, k=31):
        r = k // 2
        h, w = gray.shape
        out = np.zeros_like(gray, dtype=np.uint16)
        # พาสบนแกน Y (รวมแถวในหน้าต่าง)
        for y in range(h):
            y0 = max(0, y-r); y1 = min(h, y+r+1)
            acc = np.zeros(w, dtype=np.uint32)
            for yy in range(y0, y1):
                row = gray[yy]
                acc += row.astype(np.uint32)
            cnt = (y1 - y0)
            out[y] = (acc // cnt).astype(np.uint16)
        # พาสบนแกน X (สไลด์ค่ามัธยฐานแนวนอน)
        out2 = np.zeros_like(out)
        for y in range(h):
            acc = 0
            c = 0
            for x in range(min(r, w-1)+1):
                acc += out[y, x]; c += 1
            for x in range(w):
                xL = x - r - 1
                xR = x + r
                if xR < w:
                    acc += out[y, xR]; c += 1
                if xL >= 0:
                    acc -= out[y, xL]; c -= 1
                out2[y, x] = acc // max(c, 1)
        return out2.astype(np.uint8)

    def shadeCorrect(self, k=31):
        global data
        gray = data[:, :, 0].astype(np.int16)
        bg = self.mean_kxk(gray.astype(np.uint8), k=k).astype(np.int16)
        corr = (gray - bg + 128).clip(0, 255).astype(np.uint8)
        data = np.stack([corr, corr, corr], axis=2)

    def localMeanThreshold(self, k=31, offset=12):
        global data
        gray = data[:, :, 0].astype(np.int16)
        bg = self.mean_kxk(gray.astype(np.uint8), k=k).astype(np.int16)
        thr = (bg - offset).clip(0, 255)
        bw = (gray < thr).astype(np.uint8)
        out = (255*(1 - bw)).astype(np.uint8)
        data = np.stack([out, out, out], axis=2)

    def calculateHomography(self, srcPoints, dstPoints):
        A = np.zeros((8, 8))
        b = np.zeros(8)
        for i in range(4):
            xSrc, ySrc = srcPoints[i]
            xDst, yDst = dstPoints[i]
            A[2*i]   = [xSrc, ySrc, 1, 0, 0, 0, -xSrc*xDst, -ySrc*xDst]
            A[2*i+1] = [0, 0, 0, xSrc, ySrc, 1, -xSrc*yDst, -ySrc*yDst]
            b[2*i]   = xDst
            b[2*i+1] = yDst
        return self.gaussianElimination(A, b)

    def gaussianElimination(self, A, b):
        n = len(b)
        for i in range(n):
            maxIndex = np.argmax(np.abs(A[i:, i])) + i
            A[[i, maxIndex]] = A[[maxIndex, i]]
            b[i], b[maxIndex] = b[maxIndex], b[i]
            for k in range(i+1, n):
                factor = A[k, i] / A[i, i]
                b[k] -= factor * b[i]
                A[k, i:] -= factor * A[i, i:]
        x = np.zeros(n)
        for i in range(n-1, -1, -1):
            x[i] = (b[i] - np.dot(A[i, i+1:], x[i+1:])) / A[i, i]
        homography = np.zeros(9)
        homography[:8] = x
        homography[8] = 1
        return homography

    def invertHomography(self, H):
        det = (H[0] * (H[4] * H[8] - H[5] * H[7])
               - H[1] * (H[3] * H[8] - H[5] * H[6])
               + H[2] * (H[3] * H[7] - H[4] * H[6]))
        if det == 0:
            raise ValueError("Matrix is not invertible")
        invDet = 1.0 / det
        invH = np.zeros(9)
        invH[0] = invDet * (H[4] * H[8] - H[5] * H[7])
        invH[1] = invDet * (H[2] * H[7] - H[1] * H[8])
        invH[2] = invDet * (H[1] * H[5] - H[2] * H[4])
        invH[3] = invDet * (H[5] * H[6] - H[3] * H[8])
        invH[4] = invDet * (H[0] * H[8] - H[2] * H[6])
        invH[5] = invDet * (H[2] * H[3] - H[0] * H[5])
        invH[6] = invDet * (H[3] * H[7] - H[4] * H[6])
        invH[7] = invDet * (H[1] * H[6] - H[0] * H[7])
        invH[8] = invDet * (H[0] * H[4] - H[1] * H[3])
        return invH

    def applyHomographyToPoint(self, H, x, y):
        xh = H[0] * x + H[1] * y + H[2]
        yh = H[3] * x + H[4] * y + H[5]
        w  = H[6] * x + H[7] * y + H[8]
        xPrime = xh / w
        yPrime = yh / w
        return np.array([xPrime, yPrime])

    def applyHomography(self, H):
        global data, width, height
        data_temp = np.full((height, width, 3), 255, dtype=data.dtype)
        invH = self.invertHomography(H)
        for y in range(height):
            for x in range(width):
                sx, sy = self.applyHomographyToPoint(invH, x, y)
                ix, iy = int(round(sx)), int(round(sy))
                if 0 <= ix < width and 0 <= iy < height:
                    data_temp[y, x] = data[iy, ix]
        data = data_temp.copy()

    def applyHomographySized(self, H, out_w, out_h, bg=255):
        global data, width, height
        src_h, src_w = height, width
        dst = np.full((out_h, out_w, 3), bg, dtype=data.dtype)
        invH = self.invertHomography(H).reshape(3, 3)
        for y in range(out_h):
            for x in range(out_w):
                w = invH[2, 0]*x + invH[2, 1]*y + invH[2, 2]
                if abs(w) < 1e-9:
                    continue
                xs = (invH[0, 0]*x + invH[0, 1]*y + invH[0, 2]) / w
                ys = (invH[1, 0]*x + invH[1, 1]*y + invH[1, 2]) / w
                ix, iy = int(round(xs)), int(round(ys))
                if 0 <= ix < src_w and 0 <= iy < src_h:
                    dst[y, x] = data[iy, ix]
        data = dst
        width, height = out_w, out_h

    def get_image(self):
        # คืนสำเนา ndarray ของภาพปัจจุบัน (H,W,3) uint8
        global data
        return data.copy()

    def set_image(self, arr):
        # ตั้งภาพใหม่จาก ndarray (H,W[,3]) และอัปเดต width/height
        global data, width, height
        data = arr.astype(np.uint8)
        height, width = data.shape[:2]

# ============================ Morphology / CCL =================================
# โครงสร้างและเมธอด morphology/CCL ที่อ้างอิง state 'data' ของโมดูลนี้โดยตรง

class StructuringElement:
    elements = None
    width = 0
    height = 0
    origin = None
    ignoreElements = None

    def __init__(self, width, height, origin):
        self.width = width
        self.height = height
        if (origin.real < 0 or origin.real >= width or origin.imag < 0 or origin.imag >= height):
            self.origin = complex(0, 0)
        else:
            self.origin = origin
        self.elements = np.zeros([width, height])
        self.ignoreElements = []

    def erosion(self, se):
        global data, width, height
        mask = (se.elements.T > 0)
        if se.ignoreElements:
            for p in se.ignoreElements:
                xi, yi = int(p.real), int(p.imag)
                if 0 <= yi < se.height and 0 <= xi < se.width:
                    mask[yi, xi] = False

        ox, oy = int(se.origin.real), int(se.origin.imag)
        top, left = oy, ox
        bottom, right = se.height - 1 - oy, se.width - 1 - ox

        padded = np.pad(
            data, ((top, bottom), (left, right), (0, 0)),
            mode="constant", constant_values=0
        )

        out = np.zeros_like(data, dtype=data.dtype)
        ys, xs = np.where(mask)
        if ys.size == 0:
            out[:] = data
            data = out
            return

        for y in range(height):
            y0, y1 = y, y + se.height
            for x in range(width):
                x0, x1 = x, x + se.width
                window = padded[y0:y1, x0:x1, 0]
                v = 255 if np.all(window[ys, xs] == 255) else 0
                out[y, x, 0] = out[y, x, 1] = out[y, x, 2] = v
        data = out

    def dilation(self, se):
        global data, width, height
        mask = (se.elements.T > 0)
        if se.ignoreElements:
            for p in se.ignoreElements:
                xi, yi = int(p.real), int(p.imag)
                if 0 <= yi < se.height and 0 <= xi < se.width:
                    mask[yi, xi] = False

        ox, oy = int(se.origin.real), int(se.origin.imag)
        top, left = oy, ox
        bottom, right = se.height - 1 - oy, se.width - 1 - ox

        padded = np.pad(
            data, ((top, bottom), (left, right), (0, 0)),
            mode="constant", constant_values=0
        )

        out = np.zeros_like(data, dtype=data.dtype)
        ys, xs = np.where(mask)
        if ys.size == 0:
            out[:] = data
            data = out
            return

        for y in range(height):
            y0, y1 = y, y + se.height
            for x in range(width):
                x0, x1 = x, x + se.width
                window = padded[y0:y1, x0:x1, 0]
                v = 255 if np.any(window[ys, xs] == 255) else 0
                out[y, x, 0] = out[y, x, 1] = out[y, x, 2] = v
        data = out

    def opening(self, se, iterations: int = 1):
        it = max(1, int(iterations))
        for _ in range(it):
            self.erosion(se)
            self.dilation(se)

    def closing(self, se, iterations: int = 1):
        it = max(1, int(iterations))
        for _ in range(it):
            self.dilation(se)
            self.erosion(se)

    def connected_components(self, connectivity: int = 8, min_size: int = 1, colorize: bool = False):
        global data, width, height
        if connectivity not in (4, 8):
            raise ValueError("connectivity ต้องเป็น 4 หรือ 8")

        fg = (data[:, :, 0] == 255)
        labels = np.zeros((height, width), dtype=np.int32)

        if connectivity == 4:
            nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        else:
            nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1),
                    (-1, -1), (-1, 1), (1, -1), (1, 1)]

        label = 0
        stats = []

        # DFS แบบ stack (เชิงพื้นที่) เพื่อระบุคอมโพเนนต์และคำนวณ bbox/area
        for y in range(height):
            for x in range(width):
                if fg[y, x] and labels[y, x] == 0:
                    label += 1
                    stack = [(y, x)]
                    labels[y, x] = label
                    area = 0
                    x_min = x_max = x
                    y_min = y_max = y

                    while stack:
                        cy, cx = stack.pop()
                        area += 1
                        if cx < x_min: x_min = cx
                        if cx > x_max: x_max = cx
                        if cy < y_min: y_min = cy
                        if cy > y_max: y_max = cy

                        for dy, dx in nbrs:
                            ny, nx = cy + dy, cx + dx
                            if 0 <= ny < height and 0 <= nx < width:
                                if fg[ny, nx] and labels[ny, nx] == 0:
                                    labels[ny, nx] = label
                                    stack.append((ny, nx))

                    stats.append({
                        'label': label,
                        'area': area,
                        'bbox': (x_min, y_min, x_max, y_max)
                    })

        # กรองคอมโพเนนต์ตาม min_size (ลบฉลากอื่นทิ้ง)
        if min_size > 1 and stats:
            keep = np.zeros(label + 1, dtype=bool)
            for s in stats:
                if s['area'] >= min_size:
                    keep[s['label']] = True
            labels[~keep[labels]] = 0
            stats = [s for s in stats if s['area'] >= min_size]

        # colorize (ดีบัก): สร้างพาเล็ตแบบสุ่มแล้วระบายสีตาม labels
        if colorize:
            out = np.zeros((height, width, 3), dtype=np.uint8)
            if stats:
                rng = np.random.RandomState(12345)
                max_label = labels.max()
                palette = np.zeros((max_label + 1, 3), dtype=np.uint8)
                palette[1:] = rng.randint(64, 256, size=(max_label, 3), dtype=np.uint8)
                out = palette[labels]
            data = out

        return labels, stats