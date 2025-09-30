import os, glob
import numpy as np
from PIL import Image

# ---------- utils: load / binarize ----------
# โหลดภาพ 28×28 แล้วบังคับไบนารี 0/255 (0=หมึกดำ, 255=พื้นขาว) ตาม thr
def _load28(path, thr=128):
    a = np.array(Image.open(path).convert("L"))
    return np.where(a < thr, 0, 255).astype(np.uint8)  # 0=ink(black), 255=bg(white)

# วัดสัดส่วนจำนวนแถวที่มี "ก้อนหมึกตั้งแต่ 2 ก้อนขึ้นไป" เพื่อช่วยแยก 1 vs 4
def _row_multi_fraction(img28):
    # สัดส่วนแถวที่มี ‘ก้อนหมึก’ >= 2 ก้อน (ช่วยแยก 1 vs 4)
    I = (img28 == 0)
    H, W = I.shape
    rows_ge2 = 0
    for y in range(H):
        row = I[y]
        runs, prev = 0, False
        for x in range(W):
            cur = bool(row[x])
            if cur and not prev:
                runs += 1
            prev = cur
        if runs >= 2:
            rows_ge2 += 1
    return rows_ge2 / float(H)

# -------------------- tiny morphology on 28x28 ---------------------
# แปลง 0/255 → boolean (True แทนหมึกดำ)
def _to_bool(img):      # 0/255 -> True for ink
    return (img == 0)

# แปลง boolean (True = หมึก) → 0/255
def _from_bool(b):      # True for ink -> 0/255
    out = np.full(b.shape, 255, np.uint8)
    out[b] = 0
    return out

# erosion 3×3 หนึ่งรอบ (ขอบภาพไม่ได้ประมวลผลเต็ม)
def _erode1(img):
    B = _to_bool(img)
    H, W = B.shape
    out = np.zeros_like(B)
    for y in range(1, H-1):
        for x in range(1, W-1):
            win = B[y-1:y+2, x-1:x+2]
            out[y, x] = win.all()
    return _from_bool(out)

# dilation 3×3 หนึ่งรอบ
def _dilate1(img):
    B = _to_bool(img)
    H, W = B.shape
    out = np.zeros_like(B)
    for y in range(1, H-1):
        for x in range(1, W-1):
            win = B[y-1:y+2, x-1:x+2]
            out[y, x] = win.any()
    return _from_bool(out)

# ---------- scores ----------
# Dice coefficient ระหว่างสองภาพไบนารี (0 = หมึก, 255 = พื้น)
def _dice(a28, b28):
    A = (a28 == 0); B = (b28 == 0)
    inter = np.logical_and(A, B).sum()
    s = A.sum() + B.sum()
    return (2.0 * inter / s) if s else 0.0

# Projection profile similarity (cosine) เฉลี่ยระหว่างแนวนอนและแนวตั้ง
def _projection_score(img28, tpl28):
    Ai = (img28 == 0).astype(np.float32)
    Bi = (tpl28 == 0).astype(np.float32)
    hp_i = Ai.sum(axis=1); vp_i = Ai.sum(axis=0)
    hp_t = Bi.sum(axis=1); vp_t = Bi.sum(axis=0)

    def _cos(a, b):
        na = np.linalg.norm(a); nb = np.linalg.norm(b)
        if na == 0 or nb == 0: return 0.0
        return float((a @ b) / (na * nb))

    hs = _cos(hp_i, hp_t)
    vs = _cos(vp_i, vp_t)
    return 0.5 * (hs + vs)

# robust score: ลอง (ภาพ/เทมเพลต) ในโหมดปกติ/erode/dilate แล้วเอาคะแนนดีที่สุด
def _robust_score(img28, tpl28, mix=(0.6, 0.4)):
    img_vars = (img28, _erode1(img28), _dilate1(img28))
    tpl_vars = (tpl28, _erode1(tpl28), _dilate1(tpl28))

    best = 0.0
    for Ii in img_vars:
        for Tt in tpl_vars:
            d = _dice(Ii, Tt)
            p = _projection_score(Ii, Tt)
            s = mix[0]*d + mix[1]*p
            if s > best:
                best = s
    return best

# ---------- hole counting ----------
# นับจำนวน "รู" ภายในตัวเลข (0/1/≥2) ด้วยการ flood-fill พื้นหลังจากขอบแล้วดูส่วนที่เหลือ
def _count_holes(img28):
    G = (img28 == 255)  # True = background
    H, W = G.shape
    vis = np.zeros_like(G, bool)
    from collections import deque

    # flood-fill พื้นหลังจากขอบภาพ 4 ด้าน
    q = deque()
    for x in range(W):
        if G[0, x] and not vis[0, x]: vis[0, x] = True; q.append((0, x))
        if G[H-1, x] and not vis[H-1, x]: vis[H-1, x] = True; q.append((H-1, x))
    for y in range(H):
        if G[y, 0] and not vis[y, 0]: vis[y, 0] = True; q.append((y, 0))
        if G[y, W-1] and not vis[y, W-1]: vis[y, W-1] = True; q.append((y, W-1))

    nbrs = [(-1,0),(1,0),(0,-1),(0,1)]
    while q:
        y, x = q.popleft()
        for dy, dx in nbrs:
            ny, nx = y+dy, x+dx
            if 0 <= ny < H and 0 <= nx < W and G[ny, nx] and not vis[ny, nx]:
                vis[ny, nx] = True
                q.append((ny, nx))

    # ส่วนพื้นหลังที่ไม่ถูกแตะต้องจากขอบ → คือ "รู" ภายใน
    holes = (G & (~vis))
    seen = np.zeros_like(holes, bool)
    cnt = 0
    for y in range(H):
        for x in range(W):
            if holes[y, x] and not seen[y, x]:
                cnt += 1
                q = deque([(y, x)]); seen[y, x] = True
                while q:
                    cy, cx = q.popleft()
                    for dy, dx in nbrs:
                        ny, nx = cy+dy, cx+dx
                        if 0 <= ny < H and 0 <= nx < W and holes[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            q.append((ny, nx))
    return cnt

# map จำนวนรู → เซตตัวเลขที่อนุญาต (gate)
def _allowed_by_holes(h):
    if h >= 2:    return {8}
    elif h == 1:  return {0,6,9}
    else:         return {1,2,3,4,5,7}

# ---------- spatial stats ----------
# สัดส่วนหมึก: ซ้าย/ขวา และ TL/TR/BL/BR (ช่วย bias ทิศทาง)
def _quad_stats(img28):
    I = (img28 == 0)
    H, W = I.shape
    my, mx = H // 2, W // 2
    tot = float(I.sum() + 1e-6)
    left  = I[:, :mx].sum()   / tot
    right = I[:, mx:].sum()   / tot
    TL = I[:my, :mx].sum()    / tot
    TR = I[:my, mx:].sum()    / tot
    BL = I[ my:, :mx].sum()   / tot
    BR = I[ my:, mx:].sum()   / tot
    return dict(left=left, right=right, TL=TL, TR=TR, BL=BL, BR=BR)

# คุณลักษณะเชิงรูปทรง: กว้าง/สูง/centroid/vertical-run สูงสุด/ความลำเอียงล่างขวา
def _shape_features(img28):
    I = (img28 == 0)
    H, W = I.shape
    ys, xs = np.where(I)
    if ys.size == 0:
        return dict(w=0, h=0, cx=13.5, cy=13.5, max_vrun=0, br_bias=0.0)

    w = int(xs.max() - xs.min() + 1)
    h = int(ys.max() - ys.min() + 1)
    cx = float(xs.mean())
    cy = float(ys.mean())

    # max vertical run (ความยาวช่วงหมึกแนวตั้งที่ยาวที่สุด)
    max_vrun = 0
    for x in range(W):
        run = 0; best = 0
        for y in range(H):
            if I[y, x]: run += 1; best = max(best, run)
            else: run = 0
        if best > max_vrun: max_vrun = best

    # bottom-right vs bottom-left bias (ช่วยแยก 2/5)
    lower = slice(H//2, H)
    left  = slice(0, W//2)
    right = slice(W//2, W)
    bl = I[lower, left].sum()
    br = I[lower, right].sum()
    denom = float(max(1, bl + br))
    br_bias = (br - bl) / denom   # >0 → leaning right (favor 2), <0 → left (favor 5)

    return dict(w=w, h=h, cx=cx, cy=cy, max_vrun=max_vrun, br_bias=br_bias)

# ความคล้ายเชิงสเกลแบบเส้นตรงในช่วง [0,1] (ต่างกันมาก → คะแนนลด)
def _sim_01(a, b, sigma):
    return max(0.0, 1.0 - abs(a - b) / float(sigma))

# สัญญาณขอบขวาบริเวณส่วนบน (ช่วยตัดสิน 2 ↔ 5 ในเคสผอม)
def _right_edge_strength(img28, x_min=24, y_max=12):
    I = (img28 == 0)
    H, W = I.shape
    y_max = min(H, y_max)
    if y_max <= 0:
        return 0.0
    rows_touch = I[:y_max, x_min:].any(axis=1)
    return float(rows_touch.sum()) / float(y_max)

# รับโฟลเดอร์ (หรือรายชื่อไฟล์) แล้วทำนายชุดตัวเลขจาก norm_*.png
def recognize_digits(base_dir_or_paths, n_digits=None, thr=128, show_top3=False, k=3):
    # collect norm_* paths
    if isinstance(base_dir_or_paths, (list, tuple)):
        norm_paths = list(base_dir_or_paths)
        base_dir = os.path.dirname(norm_paths[0]) if norm_paths else "."
    else:
        base_dir = base_dir_or_paths
        if n_digits is not None:
            cand = [os.path.join(base_dir, f"norm_{i:02d}.png") for i in range(1, n_digits+1)]
            if all(os.path.exists(p) for p in cand):
                norm_paths = cand
            else:
                norm_paths = sorted(glob.glob(os.path.join(base_dir, "norm_*.png")))[:n_digits]
        else:
            norm_paths = sorted(glob.glob(os.path.join(base_dir, "norm_*.png")))
    if not norm_paths:
        raise FileNotFoundError("ไม่พบไฟล์ norm_*.png สำหรับทำนาย")

    # load templates 0..9 (+ their shape features)
    tpl_paths = [os.path.join(base_dir, f"tpl_{d}.png") for d in range(10)]
    tpls = []
    tpl_feats = []
    for p in tpl_paths:
        if not os.path.exists(p):
            raise RuntimeError(f"ไม่พบเทมเพลต: {p}")
        t = _load28(p, thr)
        tpls.append(t)
        tpl_feats.append(_shape_features(t))

    preds, topk_all = [], []

    # tunables (น้ำหนัก/โบนัส/เพนัลทีสำหรับปรับคะแนน — ตามโค้ดเดิม)
    HOLE_PENALTY = 0.30
    W_BONUS      = 0.05
    CX_BONUS     = 0.03
    VRUN_BONUS   = 0.03
    FOUR_BONUS   = 0.06

    # ↑ เพิ่มอิทธิพลฝั่งขวา/บน-ขวา เพื่อช่วย 2 ชนะ 5 ในเคสผอม
    RL_BIAS      = 0.14    # เดิม 0.12
    TRTL_BIAS    = 0.10    # เดิม 0.08

    # ↓ ลดน้ำหนักสัญญาณล่างขวา-ล่างซ้าย (br_bias) ที่ฉุดไปทาง 5
    TWOFIVE_BIAS = 0.06    # เดิม 0.08

    SIGMA_W      = 6.0
    SIGMA_CX     = 5.0

    for i, p in enumerate(norm_paths, 1):
        img28 = _load28(p, thr)
        f = _shape_features(img28)
        q = _quad_stats(img28)
        rer = _right_edge_strength(img28, x_min=23, y_max=13)

        # base scores (robust mix)
        base_sc = [_robust_score(img28, tpls[d]) for d in range(10)]

        # holes gate: จำกัดเซตตัวเลขตามจำนวนรู
        holes = _count_holes(img28)
        allowed = _allowed_by_holes(holes)
        for d in range(10):
            if d not in allowed:
                base_sc[d] -= HOLE_PENALTY

        # shape alignment กับเทมเพลต (ความกว้าง/ตำแหน่งศูนย์กลางแนวนอน)
        for d in range(10):
            tf = tpl_feats[d]
            sw  = _sim_01(f['w'],  tf['w'],  SIGMA_W)
            scx = _sim_01(f['cx'], tf['cx'], SIGMA_CX)
            base_sc[d] += W_BONUS * sw
            base_sc[d] += CX_BONUS * scx

        # bonus สำหรับเลข "1": แท่งตั้งยาว (max vertical run สูง)
        base_sc[1] += VRUN_BONUS * min(1.0, f['max_vrun'] / 22.0)

        # bonus สำหรับเลข "4": กว้างพอ/centroid ค่อนซ้าย/vertical run กลาง ๆ
        if (f['w'] >= 18) and (f['cx'] <= 12.8) and (12 <= f['max_vrun'] <= 21):
            base_sc[4] += FOUR_BONUS

        # 2 vs 5 directional biases (ขวาชนะซ้าย / บนขวาชนะบนซ้าย → เอียงไปทาง 2)
        rl   = q['right'] - q['left']                 # right-heavy → 2
        trtl = q['TR'] - q['TL']                      # top-right vs top-left
        diag = (q['TR'] + q['BR']) - (q['TL'] + q['BL'])

        base_sc[2] += RL_BIAS * rl
        base_sc[5] -= RL_BIAS * rl
        base_sc[2] += TRTL_BIAS * trtl
        base_sc[5] -= TRTL_BIAS * trtl

        # ลดอิทธิพล br_bias ไม่ให้ไปทาง 5 มากเกิน (ตัดหาง/clip และลดน้ำหนัก)
        eff_br = float(np.clip(f['br_bias'], -0.18, 0.18))   # เดิม clip [-0.25,0.25]
        base_sc[2] += 0.5*TWOFIVE_BIAS * eff_br              # ลดครึ่งหนึ่งไม่ให้ฉุดแรง
        base_sc[5] -= 0.5*TWOFIVE_BIAS * eff_br

        # --- extra boost 2 ด้วย “บน-ขวาแตะขอบ” (rer) เมื่อรูปทรงผอมและรู=0 ---
        if holes == 0 and (17 <= f['w'] <= 19) and (10 <= f['max_vrun'] <= 16):
            base_sc[2] += 0.08 * rer             # เดิม 0.06
            base_sc[5] -= 0.02 * rer             # เดิม 0.03 (ลดโทษด้าน 5)
            if (q['TR'] - q['TL']) > 0.06 and f['cx'] >= 13.2 and rer > 0.12:
                base_sc[2] += 0.02

        # --- 1 vs 4 tie-break: ใช้จำนวนแถวที่มีหลายก้อนหมึกช่วยตัดสิน ---
        row_multi = _row_multi_fraction(img28)
        if holes == 0 and (base_sc[4] - base_sc[1]) < 0.10:
            if row_multi < 0.08:          # โครงเส้นเดียว → 1
                base_sc[1] += 0.06
            elif q['TL'] > 0.10 and row_multi > 0.12:  # มีชิ้นส่วนบน-ซ้ายชัด → 4
                base_sc[4] += 0.04

        # --- 2 vs 5 tie-break เมื่อคะแนนใกล้กันมาก: รวมสัญญาณ rer/ทิศ/centroid ---
        order = np.argsort(base_sc)[::-1]
        if set(order[:2]) == {2, 5}:
            gap_5_2 = base_sc[5] - base_sc[2]
            if gap_5_2 <= 0.22:
                rl   = q['right'] - q['left']
                trtl = q['TR'] - q['TL']
                brbl = q['BR'] - q['BL']
                cxn  = (f['cx'] - 13.5) / 14.0

                # ให้ “บน-ขวาแตะขอบ” (rer) มีน้ำหนักนำ
                signal = 0.70*rer + 0.35*trtl + 0.25*rl + 0.15*cxn + 0.10*brbl

                if signal > 0.02:
                    base_sc[2] += min(0.12, 0.60*signal)

                # ถ้ายังสูสีมาก และ rer เด่น → ดัน 2 เพิ่มเล็กน้อย
                if (base_sc[5] - base_sc[2]) < 0.03 and rer > 0.12 and f['cx'] >= 13.2:
                    base_sc[2] += 0.03

            order = np.argsort(base_sc)[::-1]

        # finalize: ตัวเลือกที่คะแนนสูงสุด และ (ออปชัน) top-K
        best  = int(order[0])
        topk  = [(int(d), float(base_sc[d])) for d in order[:k]]
        if show_top3:
            print(f"[digit {i}] top3: {topk}  (holes={holes}, w={f['w']}, cx={f['cx']:.1f}, vrun={f['max_vrun']}, br_bias={f['br_bias']:.2f})")

        preds.append(str(best))
        topk_all.append(topk)

    return "".join(preds), topk_all