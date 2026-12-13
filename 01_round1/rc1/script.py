import math
import numpy as np
import cv2


# เกณฑ์คะแนนภายในขั้นต่ำของแต่ละแบบตำหนิสำหรับตัดสินเก็บหรือทิ้งกรอบของ OWLv2
THRESHOLD = {
    "bottle_broken_large": 0.2185,
    "bottle_broken_small":  0.20,
    "bottle_contamination": 0.231,
    "hazelnut_crack":       0.065,
    "hazelnut_cut":         0.24,
    "hazelnut_hole":        0.78,
    "hazelnut_print": 0.462,
    "metal_nut_bent":       0.17,
    "metal_nut_color":      0.12,
    "metal_nut_flip":       0.51,
    "metal_nut_scratch": 0.0595,
}

# ขอบเขตขนาดกรอบ (คิดเป็นสัดส่วนพื้นที่ของภาพทั้งหมด) และกฎลดกรอบซ้ำ
MIN_SIZE = 0.0004
MAX_SIZE = 0.90
MAX_BOXES = 10
OVERLAP = 0.50
SOFT_ONE_CLASS = 0.80

MAX_PER_CLASS_MAP = {
    "hazelnut_print":       1,
    "hazelnut_hole":        1,
    "bottle_contamination": 1,
    "metal_nut_scratch":    3,
}

SIZE_BOUNDS = {
    "bottle_broken_large":  (0.08,   0.80),
    "bottle_broken_small":  (0.0005, 0.28),
    "bottle_contamination": (0.015,  0.45),
    "hazelnut_crack":       (0.025,  0.55),
    "hazelnut_cut":         (0.002,  0.25),
    "hazelnut_hole":        (0.002,  0.22),
    "hazelnut_print":       (0.015,  0.22),
    "metal_nut_bent":       (0.005,  0.28),
    "metal_nut_color":      (0.004,  0.22),
    "metal_nut_flip":       (0.45,   0.95),
    "metal_nut_scratch":    (0.021,  0.38),
}

# ด่านกรองภาพปกติ (ถ้าค่าความผิดปกติทั้งภาพต่ำกว่าเกณฑ์ ให้ไม่คืนกรอบใดเลย)
NORMAL_GATE_HAZELNUT = 19.5
NORMAL_GATE_BOTTLE = 24.0
FLIP_DOF_MIDPOINT = 1.55


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)


def _contain_frac(small_b, big_b):
    w = min(small_b[2], big_b[2]) - max(small_b[0], big_b[0])
    h = min(small_b[3], big_b[3]) - max(small_b[1], big_b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area_s = max((small_b[2] - small_b[0]) * (small_b[3] - small_b[1]), 1e-6)
    return (w * h) / area_s


def _scaled_slice(arr, box, w_img, h_img):
    """Return slice of downsampled 2D array corresponding to image-space box."""
    ah, aw = arr.shape[:2]
    ax1 = max(0, min(aw - 1, int(box[0] / w_img * aw)))
    ay1 = max(0, min(ah - 1, int(box[1] / h_img * ah)))
    ax2 = max(ax1 + 1, min(aw, int(math.ceil(box[2] / w_img * aw))))
    ay2 = max(ay1 + 1, min(ah, int(math.ceil(box[3] / h_img * ah))))
    return arr[ay1:ay2, ax1:ax2] if (ay2 > ay1 and ax2 > ax1) else None


def _scaled_pct(arr, box, w_img, h_img, q):
    """Compute percentile q over box mapped into arr's downsampled grid."""
    sub = _scaled_slice(arr, box, w_img, h_img)
    return float(np.percentile(sub, q)) if sub is not None else 0.0


def _part_mask(small, bright_bg):
    g = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    g = cv2.GaussianBlur(g, (0, 0), 3)
    flag = cv2.THRESH_BINARY_INV if bright_bg else cv2.THRESH_BINARY
    _, m = cv2.threshold(g, 0, 255, flag + cv2.THRESH_OTSU)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return (m > 0).astype(np.uint8)
    big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return (lab == big).astype(np.uint8)


# น็อตโลหะ: ใช้ความสมมาตร 4 ทิศ (หมุน 90/180/270 องศา) วัดความผิดรูป คราบสี/หมึกมืด และระยะชัดของผิวสำหรับน็อตคว่ำ
def _nut_info(image, size=256):
    h_img, w_img = image.shape[:2]
    small = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    m = _part_mask(small, bright_bg=False)

    inv = 1 - m
    nh, _, sth, centh = cv2.connectedComponentsWithStats(inv)
    cx, cy = size / 2.0, size / 2.0
    best_area = 0
    for k in range(1, nh):
        x, y, bw, bh, area = sth[k]
        if x > 0 and y > 0 and x + bw < size and y + bh < size and area > best_area:
            best_area = area
            cx, cy = float(centh[k][0]), float(centh[k][1])
    if best_area == 0:
        ys, xs = np.nonzero(m)
        cx, cy = (float(xs.mean()), float(ys.mean())) if xs.size else (size / 2.0, size / 2.0)

    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    m_ext = np.zeros_like(m)
    if cnts:
        cv2.drawContours(m_ext, [max(cnts, key=cv2.contourArea)], -1, 1, thickness=cv2.FILLED)
    else:
        m_ext = m

    lab = cv2.cvtColor(cv2.GaussianBlur(small, (0, 0), 1.8), cv2.COLOR_RGB2LAB).astype(np.float32)
    feat = np.stack([lab[:, :, 0], lab[:, :, 1] * 2.5, lab[:, :, 2] * 2.5], axis=2)
    k5 = np.ones((5, 5), np.uint8)
    mf = m.astype(np.float32)
    mef = m_ext.astype(np.float32)
    diffs, sdiffs, cdiffs = [], [], []
    for ang in (90, 180, 270):
        best_d, best_dm = None, 1e9
        best_s, best_sm = None, 1e9
        best_c, best_cm = None, 1e9
        for da in (-3.0, -1.5, 0.0, 1.5, 3.0):
            Rm = cv2.getRotationMatrix2D((cx, cy), ang + da, 1.0)
            rot = cv2.warpAffine(feat, Rm, (size, size), borderMode=cv2.BORDER_REPLICATE)
            d_ch = np.maximum(feat - cv2.dilate(rot, k5), 0.0) + np.maximum(cv2.erode(rot, k5) - feat, 0.0)
            d = np.sqrt((d_ch ** 2).sum(axis=2))
            dm = float(d.mean())
            if dm < best_dm:
                best_dm, best_d = dm, d

            rot_m = cv2.warpAffine(mf, Rm, (size, size), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            ru = (rot_m > 0.5).astype(np.uint8)
            sd = (np.maximum(m.astype(np.int16) - cv2.dilate(ru, k5).astype(np.int16), 0)
                  + np.maximum(ru.astype(np.int16) - cv2.dilate(m, k5).astype(np.int16), 0)).astype(np.float32)
            sm = float(sd.sum())
            if sm < best_sm:
                best_sm, best_s = sm, sd

            rot_me = cv2.warpAffine(mef, Rm, (size, size), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            rue = (rot_me > 0.5).astype(np.uint8)
            cd = (np.maximum(m_ext.astype(np.int16) - cv2.dilate(rue, k5).astype(np.int16), 0)
                  + np.maximum(rue.astype(np.int16) - cv2.dilate(m_ext, k5).astype(np.int16), 0)).astype(np.float32)
            cm = float(cd.sum())
            if cm < best_cm:
                best_cm, best_c = cm, cd
        diffs.append(best_d)
        sdiffs.append(best_s)
        cdiffs.append(best_c)

    d_sym = np.min(diffs, axis=0)
    shape_map = cv2.GaussianBlur(np.min(sdiffs, axis=0) * 100.0, (0, 0), 2.0)
    clean_s = cv2.GaussianBlur(np.min(cdiffs, axis=0) * 100.0, (0, 0), 2.0)

    er = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    if er.sum() > 50:
        med_a = float(np.median(lab[:, :, 1][er > 0]))
        med_b = float(np.median(lab[:, :, 2][er > 0]))
        chroma_dev = np.sqrt((lab[:, :, 1] - med_a) ** 2 + (lab[:, :, 2] - med_b) ** 2) * er
        chroma_anom = np.maximum(0.0, chroma_dev - 7.0) * 4.0
        med_L_nut = float(np.median(lab[:, :, 0][er > 0]))
    else:
        chroma_dev = np.zeros((size, size), dtype=np.float32)
        chroma_anom = np.zeros((size, size), dtype=np.float32)
        med_L_nut = 110.0
    dark_ink_map = np.maximum(0.0, med_L_nut - lab[:, :, 0]) * er

    dil = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(np.float32)
    amap = cv2.GaussianBlur(np.maximum(d_sym * dil, chroma_anom), (0, 0), 2.0)

    # หาบริเวณอ้างอิงของขาที่งอ เพื่อนำไปเทียบเลือกกรอบ OWLv2 (ไม่ส่งออกเป็นกรอบ)
    bw_b = (clean_s >= 30.0).astype(np.uint8)
    nb, lab_b, st_b, _ = cv2.connectedComponentsWithStats(bw_b)
    bent_rois = []
    for k in range(1, nb):
        x, y, bw_k, bh_k, ar_k = st_b[k]
        if ar_k < 25:
            continue
        pk = float(clean_s[lab_b == k].max())
        x0, y0 = max(0, x - 6), max(0, y - 6)
        x1, y1 = min(size, x + bw_k + 6), min(size, y + bh_k + 6)
        c95 = float(np.percentile(chroma_dev[y0:y1, x0:x1], 95)) if (y1 > y0 and x1 > x0) else 0.0
        pad = 10
        roi = [
            max(0.0, (x - pad) / size * w_img),
            max(0.0, (y - pad) / size * h_img),
            min(float(w_img), (x + bw_k + pad) / size * w_img),
            min(float(h_img), (y + bh_k + pad) / size * h_img),
        ]
        bent_rois.append((pk, int(ar_k), c95, roi))
    bent_rois.sort(key=lambda z: (z[0], z[1]), reverse=True)

    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    yy, xx = np.ogrid[:size, :size]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / size
    r_in = (dist >= 0.13) & (dist < 0.18)
    r_col = (dist >= 0.18) & (dist < 0.24)
    r_bl = (dist >= 0.24) & (dist < 0.36) & (m > 0)
    g_in = float(grad[r_in].mean()) if r_in.any() else 0.0
    g_bl = float(grad[r_bl].mean()) if r_bl.any() else 1.0
    i_col = float(gray[r_col].mean()) if r_col.any() else 0.0
    i_bl = float(gray[r_bl].mean()) if r_bl.any() else 1.0
    flip_score = (g_in / max(g_bl, 1e-3)) * (i_col / max(i_bl, 1e-3))

    # ฟิสิกส์การขูดชั้นเคลือบผิวโลหะ: รอยขีดจริงทำให้เห็นเนื้อเหล็กที่อุ่นกว่า (+Lab a*) และเรียบกว่าผิวด้านปกติแบบเฉพาะจุด
    gray_c = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx_c = cv2.Sobel(gray_c, cv2.CV_32F, 1, 0, ksize=3)
    gy_c = cv2.Sobel(gray_c, cv2.CV_32F, 0, 1, ksize=3)
    gr_s = cv2.GaussianBlur(np.sqrt(gx_c * gx_c + gy_c * gy_c), (0, 0), 3.0)
    ra_l, rgr_l = [], []
    for ang in (90.0, 180.0, 270.0):
        Rm = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
        ra_l.append(cv2.warpAffine(lab[:, :, 1], Rm, (size, size), borderMode=cv2.BORDER_REPLICATE))
        rgr_l.append(cv2.warpAffine(gr_s, Rm, (size, size), borderMode=cv2.BORDER_REPLICATE))
    med_a4 = np.median(np.stack(ra_l, axis=0), axis=0)
    med_gr4 = np.median(np.stack(rgr_l, axis=0), axis=0)
    er9 = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(np.float32)
    warm_a = np.maximum(0.0, lab[:, :, 1] - med_a4) * er9
    smooth_drop = np.maximum(0.0, med_gr4 - gr_s) * er9
    coat_strip = cv2.GaussianBlur(warm_a * 3.0 + smooth_drop * 0.6, (0, 0), 2.0)
    med_L_core = float(np.median(lab[:, :, 0][er9 > 0])) if er9.sum() > 50 else med_L_nut
    non_spec = ((lab[:, :, 0] - med_L_core) <= 35.0).astype(np.float32)
    spec_glare = ((lab[:, :, 0] - med_L_core) > 40.0).astype(np.float32) * er9
    nospec_coat = cv2.GaussianBlur(np.maximum(0.0, lab[:, :, 1] - med_a4) * er9 * non_spec * 3.0, (0, 0), 2.0)
    k7_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    bevel_hat = np.maximum(cv2.morphologyEx(gray_c, cv2.MORPH_TOPHAT, k7_c), cv2.morphologyEx(gray_c, cv2.MORPH_BLACKHAT, k7_c)) * er9

    return {
        "clean_s_map": clean_s,
        "coat_strip": coat_strip,
        "nospec_coat": nospec_coat,
        "spec_glare": spec_glare,
        "bevel_hat": bevel_hat,
        "dark_ink_map": dark_ink_map,
        "amap": amap,
        "shape_map": shape_map,
        "clean_s_peak": float(clean_s.max()),
        "bent_rois": bent_rois,
        "mask": dil > 0,
        "cx": cx / size,
        "cy": cy / size,
        "img_score": float(np.percentile(amap, 99.8)),
        "flip_score": flip_score,
        "chroma_dev": chroma_dev,
    }


# ขวดแก้ว: คลี่ปากขวดแบบพิกัดเชิงขั้ว 36 ช่องมุม (ไม่ขึ้นกับการหมุน) และตรวจสิ่งแปลกปลอมในโพรงกลางขวด
def _bottle_info(image, size=256):
    h_img, w_img = image.shape[:2]
    small = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    m = _part_mask(small, bright_bg=True)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    m_clean = cv2.morphologyEx(m, cv2.MORPH_OPEN, k_open)
    if m_clean.sum() < 500:
        m_clean = m
    ys, xs = np.nonzero(m_clean)
    if xs.size == 0:
        cx, cy, rad = size / 2.0, size / 2.0, size * 0.4
    else:
        cx, cy = float(np.median(xs)), float(np.median(ys))
        rad = float(np.sqrt(m_clean.sum() / np.pi))

    lab = cv2.cvtColor(cv2.GaussianBlur(small, (0, 0), 1.5), cv2.COLOR_RGB2LAB).astype(np.float32)
    A, Rn = 360, max(16, int(rad))
    pol = cv2.warpPolar(lab, (Rn, A), (cx, cy), rad, cv2.WARP_POLAR_LINEAR)
    med = np.median(pol, axis=0, keepdims=True)
    med_hi = cv2.dilate(med, np.ones((1, 5), np.uint8))
    med_lo = cv2.erode(med, np.ones((1, 5), np.uint8))
    ex = np.maximum(pol - med_hi, 0.0) + np.maximum(med_lo - pol, 0.0)
    diff_pol = np.sqrt(ex[:, :, 0] ** 2 + 1.5 * ex[:, :, 1] ** 2 + 1.5 * ex[:, :, 2] ** 2)

    r_idx = np.arange(Rn, dtype=np.float32)[None, :] / max(Rn, 1)
    diff_pol_w = diff_pol * np.where(r_idx < 0.52, 2.5, 1.0).astype(np.float32)

    d = cv2.warpPolar(diff_pol_w, (size, size), (cx, cy), rad, cv2.WARP_POLAR_LINEAR + cv2.WARP_INVERSE_MAP)
    d = np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)

    yy, xx = np.ogrid[:size, :size]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    d = d * (dist <= rad * 0.96).astype(np.float32)

    protrude = ((m > 0) & (dist > rad * 1.02)).astype(np.float32) * 55.0
    inner = dist < rad * 0.45
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    chroma = np.sqrt((lab[:, :, 1] - 128.0) ** 2 + (lab[:, :, 2] - 128.0) ** 2)
    inner_boost = np.where(
        inner,
        np.maximum(0.0, chroma - 5.0) * 5.0
        + np.maximum(0.0, lab[:, :, 0] - 50.0) * 2.5
        + np.maximum(0.0, grad - 14.0) * 2.0,
        0.0,
    )
    amap = cv2.GaussianBlur(np.maximum(np.maximum(d, inner_boost), protrude), (0, 0), 2.0)
    fg = (dist <= rad * 1.02) | (m > 0)
    rim = (dist >= rad * 0.48) & (dist <= rad * 0.96)
    rim_wide = (dist >= rad * 0.45) & (dist <= rad * 0.96)
    inner_wide = dist < rad * 0.48
    cav_anom_map = ((amap >= 34.0) & (inner_wide | (dist > rad * 1.02))).astype(np.float32)

    rim_ring = (dist >= rad * 0.45) & (dist <= rad * 0.98)
    rim_hot = ((amap >= 35.0) & rim_ring).astype(np.uint8)
    rim_hot_px = int(rim_hot.sum())
    ang_deg = np.degrees(np.arctan2(yy - cy, xx - cx)) % 360.0
    hot_bins = np.zeros(36, dtype=np.int32)
    for av in ang_deg[rim_hot > 0]:
        hot_bins[int(av // 10) % 36] += 1
    hb_flag = (hot_bins >= 3).astype(np.int32)
    rim_hot_bins = int(hb_flag.sum())
    rim_opp_pairs = sum(1 for i in range(18) if hb_flag[i] and hb_flag[i + 18])

    # บริเวณอ้างอิงปากขวดที่ผิดปกติสำหรับนำไปเทียบเลือกกรอบ OWLv2 (ไม่ส่งออกเป็นกรอบ)
    ys_u, xs_u = np.nonzero(rim_hot)
    if xs_u.size >= 20:
        pad = 8
        rim_region_roi = [
            max(0.0, (xs_u.min() - pad) / size * w_img),
            max(0.0, (ys_u.min() - pad) / size * h_img),
            min(float(w_img), (xs_u.max() + pad) / size * w_img),
            min(float(h_img), (ys_u.max() + pad) / size * h_img),
        ]
    else:
        rim_region_roi = None

    nr, lab_r, st_r, _ = cv2.connectedComponentsWithStats(rim_hot)
    rim_comp_rois = []
    for k in range(1, nr):
        x, y, bw, bh, ar = st_r[k]
        if ar < 12:
            continue
        pk = float(amap[lab_r == k].max())
        pad = 7
        roi = [
            max(0.0, (x - pad) / size * w_img),
            max(0.0, (y - pad) / size * h_img),
            min(float(w_img), (x + bw + pad) / size * w_img),
            min(float(h_img), (y + bh + pad) / size * h_img),
        ]
        rim_comp_rois.append((ar * pk, int(ar), pk, roi))
    rim_comp_rois.sort(key=lambda z: z[0], reverse=True)

    # การกระโดดความสว่างเชิงมุมบนแถบปากขวด (High-Pass Angular Jump) ไม่ขึ้นกับการหมุนภาพ
    r_lo_b, r_hi_b = int(Rn * 0.48), int(Rn * 0.96)
    pol_L_rim = pol[:, r_lo_b:r_hi_b, 0]
    dL_ang = np.abs(pol_L_rim - np.roll(pol_L_rim, 5, axis=0))
    aj_pol = np.maximum(0.0, dL_ang - np.percentile(dL_ang, 75, axis=0, keepdims=True))
    aj_p995 = float(np.percentile(aj_pol, 99.5)) if aj_pol.size else 0.0
    full_aj = np.zeros((A, Rn), dtype=np.float32)
    full_aj[:, r_lo_b:r_hi_b] = aj_pol
    cart_aj = cv2.warpPolar(full_aj, (size, size), (cx, cy), rad, cv2.WARP_POLAR_LINEAR + cv2.WARP_INVERSE_MAP)
    cart_aj = np.nan_to_num(cart_aj, nan=0.0, posinf=0.0, neginf=0.0)

    return {
        "cart_aj": cart_aj,
        "aj_p995": aj_p995,
        "amap": amap,
        "mask": fg,
        "cx": cx / size,
        "cy": cy / size,
        "rad": rad / size,
        "img_score": float(np.percentile(amap, 99.8)),
        "inner_score": float(np.percentile(amap[inner], 99.0)) if inner.any() else 0.0,
        "inner_p98": float(np.percentile(amap[inner], 98.5)) if inner.any() else 0.0,
        "inner_max": float(amap[inner].max()) if inner.any() else 0.0,
        "rim_score": float(np.percentile(amap[rim_wide], 99.5)) if rim_wide.any() else 0.0,
        "rim_p99": float(np.percentile(amap[rim], 99.5)) if rim.any() else 0.0,
        "protrude_frac": float(((m > 0) & (dist > rad * 1.03)).mean()),
        "cav_anom_map": cav_anom_map,
        "total_cav_anom": float(cav_anom_map.sum()),
        "rim_hot_px": rim_hot_px,
        "rim_hot_bins": rim_hot_bins,
        "rim_opp_pairs": rim_opp_pairs,
        "rim_region_roi": rim_region_roi,
        "rim_comp_rois": rim_comp_rois,
    }


# เฮเซลนัท: เปรียบเทียบสีและความสว่างกับผิวเปลือกรอบข้าง เพื่อตรวจหารอยร้าว รู และรอยหมึกขาว

def _frangi_dark_valley(gray_f32, mask_u8):
    """กรองร่องรอยร้าวแบบ 2D Hessian Frangi (ไม่ขึ้นกับการหมุนภาพ ใช้ NumPy + OpenCV เท่านั้น)"""
    best = np.zeros_like(gray_f32, dtype=np.float32)
    for sig in (1.5, 3.0, 5.0):
        g = cv2.GaussianBlur(gray_f32, (0, 0), sig)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) * 0.25
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) * 0.25
        dxx = cv2.Sobel(gx, cv2.CV_32F, 1, 0, ksize=3) * 0.25 * (sig * sig)
        dyy = cv2.Sobel(gy, cv2.CV_32F, 0, 1, ksize=3) * 0.25 * (sig * sig)
        dxy = cv2.Sobel(gx, cv2.CV_32F, 0, 1, ksize=3) * 0.25 * (sig * sig)
        tr = dxx + dyy
        diff = np.sqrt((dxx - dyy) ** 2 + 4.0 * dxy * dxy)
        l1 = 0.5 * (tr - diff)
        l2 = 0.5 * (tr + diff)
        swap = np.abs(l1) > np.abs(l2)
        la = np.where(swap, l2, l1)
        lb = np.where(swap, l1, l2)
        rb2 = (la / (lb + 1e-6)) ** 2
        s2 = la * la + lb * lb
        resp = np.where(lb > 0, np.exp(-rb2 / 0.5) * (1.0 - np.exp(-s2 / 288.0)) * lb, 0.0)
        best = np.maximum(best, resp.astype(np.float32))
    return best * mask_u8.astype(np.float32)


def _morph_skel_max(bw_u8):
    """วัดความยาวเส้นโครงกระดูกด้วย morphology (ไม่ใช้ cv2.ximgproc)"""
    img = (bw_u8 > 0).astype(np.uint8) * 255
    skel = np.zeros_like(img)
    elem = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    for _ in range(35):
        er = cv2.erode(img, elem)
        skel = cv2.bitwise_or(skel, cv2.subtract(img, cv2.dilate(er, elem)))
        img = er
        if cv2.countNonZero(img) == 0:
            break
    n, _, st, _ = cv2.connectedComponentsWithStats((skel > 0).astype(np.uint8))
    return max((int(st[k, cv2.CC_STAT_AREA]) for k in range(1, n)), default=0)

def _hazel_info(image, size=256):
    h_img, w_img = image.shape[:2]
    small = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    m = _part_mask(small, bright_bg=False)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    m_filled = np.zeros_like(m)
    if cnts:
        cv2.drawContours(m_filled, [max(cnts, key=cv2.contourArea)], -1, 1, thickness=cv2.FILLED)
    else:
        m_filled = m

    lab = cv2.cvtColor(cv2.GaussianBlur(small, (0, 0), 1.2), cv2.COLOR_RGB2LAB).astype(np.float32)
    mf = m_filled.astype(np.float32)
    mf_blur = cv2.GaussianBlur(mf, (0, 0), 14.0) + 1e-6
    local_bg = np.stack([cv2.GaussianBlur(lab[:, :, ch] * mf, (0, 0), 14.0) / mf_blur for ch in range(3)], axis=2)
    local_diff = np.sqrt(((lab - local_bg) ** 2).sum(axis=2))

    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    white_boost = np.where((hsv[:, :, 2] > 175) & (hsv[:, :, 1] < 70), 60.0, 0.0).astype(np.float32)
    dark_boost = np.where((lab[:, :, 0] < 38.0) & (m_filled > 0), (38.0 - lab[:, :, 0]) * 2.5, 0.0).astype(np.float32)

    eroded = cv2.erode(m_filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(np.float32)
    amap = cv2.GaussianBlur(np.maximum(local_diff, np.maximum(white_boost, dark_boost)) * eroded, (0, 0), 2.0)

    er_sh = cv2.erode(m_filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    g_small = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    dark_hole_map = ((g_small < 48.0) & (er_sh > 0)).astype(np.float32)

    # บริเวณอ้างอิงรอยร้าวสำหรับนำไปเทียบเลือกกรอบ OWLv2 (ไม่ส่งออกเป็นกรอบ)
    hot20_px = int((amap >= 20.0).sum())
    ys, xs = np.nonzero(amap >= 18.0)
    if xs.size >= 30:
        pad = 5
        crack_region_roi = [
            max(0.0, (xs.min() - pad) / size * w_img),
            max(0.0, (ys.min() - pad) / size * h_img),
            min(float(w_img), (xs.max() + pad) / size * w_img),
            min(float(h_img), (ys.max() + pad) / size * h_img),
        ]
    else:
        crack_region_roi = None

    er13 = cv2.erode(m_filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    frangi_map = _frangi_dark_valley(g_small, er13)
    frangi_p995 = float(np.percentile(frangi_map[er13 > 0], 99.5)) if er13.any() else 0.0
    frangi_skel = _morph_skel_max((frangi_map >= 10.0).astype(np.uint8)) if frangi_p995 >= 55.0 else 0
    ys_f, xs_f = np.nonzero(frangi_map >= 10.0)
    if xs_f.size >= 15:
        frangi_roi = [
            max(0.0, (xs_f.min() - 6) / size * w_img),
            max(0.0, (ys_f.min() - 6) / size * h_img),
            min(float(w_img), (xs_f.max() + 6) / size * w_img),
            min(float(h_img), (ys_f.max() + 6) / size * h_img),
        ]
    else:
        frangi_roi = None

    return {
        "frangi_map": frangi_map,
        "frangi_p995": frangi_p995,
        "frangi_skel": frangi_skel,
        "frangi_roi": frangi_roi,
        "amap": amap,
        "mask": m_filled > 0,
        "img_score": float(np.percentile(amap, 99.8)),
        "dark_hole_map": dark_hole_map,
        "total_dark_hole": float(dark_hole_map.sum()),
        "hot20_px": hot20_px,
        "crack_region_roi": crack_region_roi,
    }


# หารูขนาดเล็กบนเฮเซลนัทที่ความละเอียดเต็มเพื่อใช้เป็นหลักฐานแยกหลุมกลมออกจากรอยร้าว
def _hazel_fullres_holes(gray_full, mask_small, h_img, w_img):
    m_f = cv2.resize(mask_small.astype(np.uint8), (w_img, h_img), interpolation=cv2.INTER_NEAREST)
    k_er = max(15, int(min(h_img, w_img) * 0.04))
    er_f = cv2.erode(m_f, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_er, k_er)))
    bg_f = cv2.GaussianBlur(gray_full, (0, 0), 25.0)
    dd_f = (bg_f - gray_full) * er_f
    bw_h = ((gray_full < 48.0) & (dd_f > 28.0) & (er_f > 0)).astype(np.uint8)
    nh, lab_h, st_h, _ = cv2.connectedComponentsWithStats(bw_h)
    blobs = []
    for k in range(1, nh):
        x, y, bw_k, bh_k, ar_k = st_h[k]
        if ar_k < 25:
            continue
        ar_r = max(bw_k, bh_k) / max(min(bw_k, bh_k), 1)
        fill = ar_k / max(bw_k * bh_k, 1)
        pk_d = float(dd_f[lab_h == k].max())
        pad = max(14, int(0.45 * max(bw_k, bh_k)))
        roi = [
            max(0.0, float(x - pad)),
            max(0.0, float(y - pad)),
            min(float(w_img), float(x + bw_k + pad)),
            min(float(h_img), float(y + bh_k + pad)),
        ]
        blobs.append((int(ar_k), ar_r, fill, pk_d, roi))
    blobs.sort(key=lambda z: z[0], reverse=True)
    return blobs


def _select_owl_box_by_evidence(detections, lbl, ref_roi, amap_bin=None, w_img=1, h_img=1, min_iou=0.28, min_sc=0.0, dens_w=0.0):
    """เลือกกรอบ OWLv2 เดิม (ป้ายตรงกัน) ที่ทับกับบริเวณความผิดปกติมากที่สุด (ไม่สร้างกรอบใหม่)"""
    best_rank, best_box = 0.0, None
    tot = float(amap_bin.sum()) if amap_bin is not None else 0.0
    ah, aw = (amap_bin.shape[:2]) if amap_bin is not None else (0, 0)
    for d in detections:
        if d["label"] != lbl or d["score"] < min_sc:
            continue
        bx = d["box"]
        iv = iou(bx, ref_roi) if ref_roi is not None else 0.0
        if iv < min_iou:
            continue
        if amap_bin is not None and tot > 1.0:
            x1 = max(0, min(aw - 1, int(bx[0] / w_img * aw)))
            y1 = max(0, min(ah - 1, int(bx[1] / h_img * ah)))
            x2 = max(x1 + 1, min(aw, int(math.ceil(bx[2] / w_img * aw))))
            y2 = max(y1 + 1, min(ah, int(math.ceil(bx[3] / h_img * ah))))
            cov = float(amap_bin[y1:y2, x1:x2].sum()) / tot
            dens = float(amap_bin[y1:y2, x1:x2].mean())
            rank = (1.0 - dens_w) * (0.75 * iv + 0.25 * cov) + dens_w * dens
        else:
            rank = iv
        if rank > best_rank:
            best_rank, best_box = rank, list(bx)
    return best_box


def _select_owl_box_by_iou(detections, lbl, ref_roi, min_iou=0.30):
    """เลือกกรอบ OWLv2 เดิม (ป้ายตรงกัน) ที่มีค่า IoU กับบริเวณอ้างอิงสูงสุด (ไม่สร้างกรอบใหม่)"""
    best_iv, best_box = min_iou, None
    for d in detections:
        if d["label"] == lbl:
            iv = iou(d["box"], ref_roi)
            if iv >= best_iv:
                best_iv, best_box = iv, list(d["box"])
    return best_box



def _tint_maps(image, mask, w_img, h_img):
    """ภาพความละเอียดเต็มของน็อต: ความสว่างและความเบี่ยงสีเทียบกับค่ากลางของเนื้อเหล็กทั้งชิ้น"""
    mf = cv2.erode(cv2.resize(mask.astype(np.uint8), (w_img, h_img), interpolation=cv2.INTER_NEAREST), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    if mf.sum() <= 1000:
        return {"ok": False}
    lf = cv2.cvtColor(cv2.GaussianBlur(image, (0, 0), 1.0), cv2.COLOR_RGB2LAB).astype(np.float32)
    mL, ma, mb = [float(np.median(lf[:, :, k][mf > 0])) for k in range(3)]
    return {"ok": True, "mf": mf, "dL": lf[:, :, 0] - mL, "dch": np.sqrt((lf[:, :, 1] - ma) ** 2 + (lf[:, :, 2] - mb) ** 2)}


def _bright_tint(t, x1, y1, x2, y2):
    """ความสว่างเฉลี่ย (เทียบเนื้อเหล็ก) ของพิกเซลที่สีเบี่ยงมากที่สุด 1% ในกรอบ"""
    m = t["mf"][y1:y2, x1:x2] > 0
    if m.sum() < 30:
        return 0.0
    v = t["dch"][y1:y2, x1:x2][m]
    top = v >= np.percentile(v, 99)
    return float(t["dL"][y1:y2, x1:x2][m][top].mean())


def _bottle_tan_maps(image, info):
    """วัดขอบที่ตัดขวางวงแหวนปากขวด (|g_t| เกิน |g_r|) ที่ความละเอียดเต็ม ไม่ขึ้นกับการหมุนภาพ"""
    h_img, w_img = image.shape[:2]
    cx, cy, rad = info["cx"] * w_img, info["cy"] * h_img, info["rad"] * w_img
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g_s = cv2.GaussianBlur(gray, (3, 3), 0.8)
    gx = cv2.Sobel(g_s, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g_s, cv2.CV_32F, 0, 1, ksize=3)
    g_m = cv2.GaussianBlur(gray, (0, 0), 2.0)
    gxm = cv2.Sobel(g_m, cv2.CV_32F, 1, 0, ksize=3)
    gym = cv2.Sobel(g_m, cv2.CV_32F, 0, 1, ksize=3)
    yy, xx = np.mgrid[:h_img, :w_img].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    rr = np.sqrt(dx * dx + dy * dy)
    inv_r = 1.0 / np.maximum(rr, 1.0)
    ct, st = dx * inv_r, dy * inv_r
    rim_m = ((rr >= 0.35 * rad) & (rr <= 0.96 * rad)).astype(np.float32)
    g_tan = np.abs(-gx * st + gy * ct) * rim_m
    g_rad = np.abs(gx * ct + gy * st) * rim_m
    e1 = np.maximum(0.0, g_tan - g_rad)
    e12 = np.maximum(0.0, g_tan - 1.2 * g_rad)
    gtm = np.abs(-gxm * st + gym * ct) * rim_m
    grm = np.abs(gxm * ct + gym * st) * rim_m
    em1 = np.maximum(0.0, gtm - grm)
    return {"e1": e1, "e12": e12, "em1": em1, "g_tan": g_tan, "g_rad": g_rad}

def _rank_owl_candidates(image, detections):
    """จัดอันดับและคัดเลือกเฉพาะกรอบจาก OWLv2 ด้วยหลักฐานภาพจาก OpenCV (ไม่สร้างกรอบใหม่)"""
    if not detections:
        return []

    h_img, w_img = image.shape[:2]
    lbl0 = detections[0]["label"]
    if lbl0.startswith("bottle_"):
        part = "bottle"
        info = _bottle_info(image)
    elif lbl0.startswith("metal_nut_"):
        part = "metal_nut"
        info = _nut_info(image)
    else:
        part = "hazelnut"
        info = _hazel_info(image)

    # หากทั้งชิ้นงานดูปกติ ให้ทิ้งกรอบทั้งหมด
    if part == "hazelnut" and info["img_score"] < NORMAL_GATE_HAZELNUT:
        has_strong_hz = any((d["label"] in ("hazelnut_hole", "hazelnut_cut") and d["score"] >= 0.35) for d in detections)
        if not has_strong_hz and info["frangi_p995"] < 75.0:
            return []
    if part == "bottle" and info["img_score"] < NORMAL_GATE_BOTTLE:
        return []

    amap = info["amap"]
    ah, aw = amap.shape[:2]
    mask = info["mask"]

    white_full = gray_full = None
    total_white = 0.0
    hole_blobs = []
    if part == "hazelnut":
        hsv_full = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        white_full = (hsv_full[:, :, 2] > 180) & (hsv_full[:, :, 1] < 65)
        total_white = float(white_full.sum())
        gray_full = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        if total_white < 350:
            hole_blobs = _hazel_fullres_holes(gray_full, mask, h_img, w_img)

    is_flip = (part == "metal_nut") and (info["flip_score"] >= FLIP_DOF_MIDPOINT)
    flip_prob = 1.0 / (1.0 + math.exp(-(info["flip_score"] - FLIP_DOF_MIDPOINT) * 4.5)) if part == "metal_nut" else 0.0

    raw_max = {}
    for d in detections:
        l = d["label"]
        bx = d["box"]
        sz_r = ((bx[2] - bx[0]) * (bx[3] - bx[1])) / max(w_img * h_img, 1)
        lo_r, hi_r = SIZE_BOUNDS[l]
        if sz_r < lo_r or sz_r > hi_r:
            continue
        if d["score"] > raw_max.get(l, 0.0):
            raw_max[l] = float(d["score"])

    scored = []
    best_flip_box = None
    best_flip_sc = -1.0

    _tint = {}
    _refl_boxes = []
    # คำนวณคะแนนหลักฐานภายในสำหรับกรอบแต่ละใบของ OWLv2 เพื่อใช้ตัดสินเก็บหรือทิ้งเท่านั้น
    for d in detections:
        lbl = d["label"]
        x1, y1, x2, y2 = d["box"]
        ix1, iy1 = max(0, int(x1)), max(0, int(y1))
        ix2, iy2 = min(w_img, int(math.ceil(x2))), min(h_img, int(math.ceil(y2)))
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        bw_px, bh_px = ix2 - ix1, iy2 - iy1
        size = ((x2 - x1) * (y2 - y1)) / (w_img * h_img)
        sc = float(d["score"])
        if size < MIN_SIZE or (size > MAX_SIZE and lbl != "metal_nut_flip"):
            continue

        mx1 = max(0, min(aw - 1, int(x1 / w_img * aw)))
        my1 = max(0, min(ah - 1, int(y1 / h_img * ah)))
        mx2 = max(mx1 + 1, min(aw, int(math.ceil(x2 / w_img * aw))))
        my2 = max(my1 + 1, min(ah, int(math.ceil(y2 / h_img * ah))))

        if part == "metal_nut":
            if lbl == "metal_nut_flip":
                if size >= 0.45 and sc > best_flip_sc:
                    best_flip_sc = sc
                    best_flip_box = list(d["box"])
                continue
            elif is_flip:
                continue

        lo_s, hi_s = SIZE_BOUNDS[lbl]
        if size < lo_s or size > hi_s:
            continue
        min_mfrac = 0.15 if lbl == "metal_nut_bent" else 0.25
        if float(mask[my1:my2, mx1:mx2].mean()) < min_mfrac:
            continue

        patch = amap[my1:my2, mx1:mx2]
        if patch.size == 0:
            continue
        p_box = float(np.percentile(patch, 98))
        img_peak = max(info["img_score"], 1e-3)
        rel = p_box / img_peak

        if part == "hazelnut":
            if lbl == "hazelnut_cut":
                if p_box < 16.0:
                    sc *= 0.35
            else:
                if p_box < 18.0 or rel < 0.45:
                    sc *= 0.25
                elif rel >= 0.80 and p_box >= 22.0:
                    sc = min(0.98, sc * 1.25)
        elif lbl == "bottle_broken_small":
            if p_box < 22.0 or rel < 0.45:
                sc *= 0.25
            elif rel >= 0.80 and p_box >= 45.0:
                sc = min(0.98, sc * 1.25)
        elif lbl == "bottle_contamination":
            if p_box < 25.0 or rel < 0.40:
                sc *= 0.25
            elif p_box >= 55.0:
                sc = min(0.98, sc * 1.30)
        elif lbl == "bottle_broken_large":
            if info["rim_score"] < 32.0:
                sc *= 0.30
        elif lbl == "metal_nut_color":
            if p_box < 20.0:
                sc *= 0.40
            elif p_box >= 45.0:
                sc = min(0.98, sc * 1.15)

        cx_b = (x1 + x2) / (2.0 * w_img)
        cy_b = (y1 + y2) / (2.0 * h_img)

        if lbl == "hazelnut_print":
            wbox = white_full[iy1:iy2, ix1:ix2]
            wfrac = float(wbox.mean())
            if wfrac < 0.03:
                continue
            wcov = float(wbox.sum()) / max(total_white, 1.0)
            tight = min(1.0, wfrac / 0.10)
            sc = min(0.98, 0.10 + 0.75 * (wcov ** 1.3) * (0.4 + 0.6 * tight))

        elif lbl == "hazelnut_hole":
            wfrac = float(white_full[iy1:iy2, ix1:ix2].mean())
            crop_g = gray_full[iy1:iy2, ix1:ix2]
            if wfrac > 0.03 or float(np.percentile(crop_g, 2)) > 55.0:
                continue
            if bw_px >= 6 and bh_px >= 6:
                aspect = max(bw_px, bh_px) / max(min(bw_px, bh_px), 1)
                ex1, ey1 = max(0, ix1 - int(0.2 * bw_px)), max(0, iy1 - int(0.2 * bh_px))
                ex2, ey2 = min(w_img, ix2 + int(0.2 * bw_px)), min(h_img, iy2 + int(0.2 * bh_px))
                outer_g = gray_full[ey1:ey2, ex1:ex2]
                cy1, cy2 = int(0.30 * bh_px), max(int(0.30 * bh_px) + 1, int(0.70 * bh_px))
                cx1, cx2 = int(0.30 * bw_px), max(int(0.30 * bw_px) + 1, int(0.70 * bw_px))
                core_p10 = float(np.percentile(crop_g[cy1:cy2, cx1:cx2], 10))
                surr_p70 = float(np.percentile(outer_g, 70))
                contrast = surr_p70 - core_p10
                total_dh = info["total_dark_hole"]
                if size > 0.12 or aspect > 2.0 or contrast < 26.0 or core_p10 > 62.0:
                    sc *= 0.15
                elif total_dh >= 3.0 and (total_dh / (aw * ah)) < 0.035:
                    dbox = info["dark_hole_map"][my1:my2, mx1:mx2]
                    dcov = float(dbox.sum()) / total_dh
                    ddens = float(dbox.mean())
                    if dcov >= 0.60 and contrast >= 34.0:
                        tight = min(1.0, ddens / 0.15)
                        cv_sc = 0.20 + 0.70 * dcov * (0.35 + 0.65 * tight)
                        sc = min(0.98, 0.45 * sc + 0.55 * cv_sc)
                    else:
                        sc *= 0.35
                else:
                    sc *= 0.30

        elif lbl in ("hazelnut_cut", "hazelnut_crack"):
            if float(white_full[iy1:iy2, ix1:ix2].mean()) > 0.025:
                continue
            if lbl == "hazelnut_cut" and info["img_score"] < NORMAL_GATE_HAZELNUT and sc < 0.35:
                continue
            if lbl == "hazelnut_crack" and size >= 0.35 and info["frangi_skel"] == 0 and info["hot20_px"] < 650:
                sc *= 0.30

        elif lbl == "bottle_broken_small":
            r_rel = math.hypot(cx_b - info["cx"], cy_b - info["cy"]) / max(info["rad"], 1e-6)
            if r_rel < 0.25:
                continue
            is_cavity_dirty = (info["inner_p98"] >= 42.0) or (info["protrude_frac"] > 0.002)
            if is_cavity_dirty and info["rim_p99"] < 60.0:
                sc *= 0.25
            elif (not is_cavity_dirty) and (info["rim_hot_bins"] <= 7 or (info["rim_opp_pairs"] == 0 and size >= 0.05 and raw_max.get("bottle_broken_small", 0.0) >= 0.12 and raw_max.get("bottle_broken_large", 0.0) < 0.20)):
                ajp = info["cart_aj"][my1:my2, mx1:mx2]
                aj_box = float(np.percentile(ajp, 99)) if ajp.size else 0.0
                if info["aj_p995"] >= 42.0 and aj_box >= 46.0 and info["rim_hot_px"] >= 140 and sc >= 0.085:
                    sc = min(0.98, sc * 1.48)

        elif lbl == "bottle_broken_large":
            is_cavity_dirty = (info["inner_p98"] >= 42.0) or (info["protrude_frac"] > 0.002)
            has_wide_owl_l = (
                info["rim_hot_bins"] >= 10
                and raw_max.get("bottle_broken_large", 0.0) >= raw_max.get("bottle_contamination", 0.0) + 0.05
            )
            if is_cavity_dirty and info["rim_p99"] < 60.0 and not has_wide_owl_l:
                sc *= 0.25
            elif (not is_cavity_dirty) and info["rim_opp_pairs"] >= 1 and info["rim_hot_px"] >= 450 and d["score"] >= 0.175 and d["score"] >= raw_max.get("bottle_broken_small", 0.0) + 0.04:
                sc = max(sc, 0.22)

        elif lbl == "bottle_contamination":
            r_rel = math.hypot(cx_b - info["cx"], cy_b - info["cy"]) / max(info["rad"], 1e-6)
            if r_rel > 0.72:
                continue
            if r_rel < 0.40 and info["inner_score"] < 18.0:
                sc *= 0.25
            in_p98 = info["inner_p98"]
            has_protrude = info["protrude_frac"] > 0.002
            is_cavity_dirty = (in_p98 >= 42.0) or has_protrude
            if not is_cavity_dirty:
                # กรณีเศษสิ่งแปลกปลอมขนาดเล็กในโพรงกลางขวดโดยที่ปากขวดยังไม่แตกเป็นวงกว้าง
                p_in_max = float(patch.max()) if patch.size else 0.0
                if (
                    info["rim_hot_px"] < 380
                    and info["inner_max"] >= 46.0
                    and p_in_max >= 42.0
                    and sc >= 0.06
                ):
                    sc = round(max(sc, 0.38), 4)
                elif (
                    info["rim_hot_px"] >= 500
                    and raw_max.get("bottle_contamination", 0.0) > max(raw_max.get("bottle_broken_small", 0.0), raw_max.get("bottle_broken_large", 0.0))
                    and sc >= 0.12
                ):
                    sc = round(max(sc, 0.36), 4)
                else:
                    sc *= 0.15
            elif info["total_cav_anom"] >= 15.0:
                cbox = info["cav_anom_map"][my1:my2, mx1:mx2]
                ccov = float(cbox.sum()) / info["total_cav_anom"]
                cdens = float(cbox.mean())
                tight = min(1.0, cdens / 0.20)
                cv_conf = min(1.0, (max(in_p98, 70.0 if has_protrude else 0.0) - 35.0) / 80.0)
                sc = min(0.98, 0.5 * sc + 0.55 * cv_conf * (ccov ** 1.1) * (0.4 + 0.6 * tight))

        elif lbl == "metal_nut_bent":
            r_rel = math.hypot(cx_b - info["cx"], cy_b - info["cy"])
            if r_rel < 0.20:
                continue
            spatch = info["shape_map"][my1:my2, mx1:mx2]
            s_p98 = float(np.percentile(spatch, 98)) if spatch.size else 0.0
            cpatch = info["chroma_dev"][my1:my2, mx1:mx2]
            c_p95 = float(np.percentile(cpatch, 95)) if cpatch.size else 0.0
            if s_p98 >= 55.0 and c_p95 < 10.0:
                sc = min(0.98, sc * 1.25)
            elif s_p98 < 20.0 and c_p95 >= 10.0:
                sc *= 0.50

            if info["clean_s_peak"] < 45.0 and raw_max.get("metal_nut_scratch", 0.0) >= 0.09 and (sc < 0.23 or any(z["label"] == "metal_nut_scratch" and z["score"] >= 0.12 and max((q["score"] for q in detections if q["label"] == "metal_nut_bent" and iou(q["box"], z["box"]) >= 0.45), default=0.0) < z["score"] * 0.5 for z in detections)):
                sc *= 0.55

        elif lbl == "metal_nut_color":
            # หมึกและสีดูดแสง: ถ้าพิกเซลที่มีสีสว่างกว่าเนื้อเหล็กมาก แปลว่าเป็นแสงสะท้อนบนผิวเอียง (ปลายขา รอยพับ) ไม่ใช่คราบสี
            if not _tint:
                _tint.update(_tint_maps(image, mask, w_img, h_img))
            if _tint["ok"] and _bright_tint(_tint, ix1, iy1, ix2, iy2) >= 60.0:
                _refl_boxes.append(list(d["box"]))
            cdev = info["chroma_dev"][my1:my2, mx1:mx2]
            if cdev.size and float(np.percentile(cdev, 95)) > 8.0:
                sc = min(0.98, sc * 1.45)

        elif lbl == "metal_nut_scratch":
            if size > 0.30:
                cp_w = info["coat_strip"][my1:my2, mx1:mx2]
                c95_w = float(np.percentile(cp_w, 95)) if cp_w.size else 0.0
                if c95_w < 18.0:
                    continue

        scored.append({"label": lbl, "score": round(sc, 4), "orig_sc": float(d["score"]), "box": list(d["box"]), "_sz": size})

    # น็อตคว่ำ: เลือกกรอบ OWLv2 เดิมที่คลุมชิ้นงานทั้งชิ้น
    if part == "metal_nut" and best_flip_box is not None:
        scored.append({"label": "metal_nut_flip", "score": round(float(flip_prob), 4), "box": best_flip_box, "_sz": 0.7})

    # น็อตรอยขีด: เมื่อกรอบ OWLv2 ใบใหญ่คลุมกรอบ OWLv2 ย่อยหลายรอย ให้เลือกเก็บกรอบย่อยแทน
    if part == "metal_nut":
        sc_boxes = [d for d in scored if d["label"] == "metal_nut_scratch"]
        other_boxes = [d for d in scored if d["label"] != "metal_nut_scratch"]
        if len(sc_boxes) >= 3:
            sc_boxes.sort(key=lambda x: x["score"], reverse=True)
            to_drop, boosts = set(), {}
            for i, big in enumerate(sc_boxes):
                if big["_sz"] < 0.14 or big["score"] < THRESHOLD["metal_nut_scratch"]:
                    continue
                children = []
                min_child_ratio = 0.50
                for j, sm in enumerate(sc_boxes):
                    if j == i or sm["_sz"] >= 0.45 * big["_sz"]:
                        continue
                    if sm["score"] < min_child_ratio * big["score"]:
                        continue
                    if _contain_frac(sm["box"], big["box"]) >= 0.75:
                        if all(iou(sm["box"], sc_boxes[k]["box"]) < 0.15 for k in children):
                            children.append(j)
                if len(children) >= 2:
                    to_drop.add(i)
                    for k in children[:2]:
                        boosts[k] = max(boosts.get(k, sc_boxes[k]["score"]), round(big["score"] * 0.98, 4))
            new_sc = []
            for idx_s, d in enumerate(sc_boxes):
                if idx_s in to_drop:
                    continue
                if idx_s in boosts:
                    d = dict(d, score=boosts[idx_s])
                new_sc.append(d)
            scored = other_boxes + new_sc

    # ฟิสิกส์การขูดชั้นเคลือบโลหะ (ทำหลังแตกกรอบใหญ่เพื่อไม่รบกวนสัดส่วนกรอบแม่-ลูก)
    if part == "metal_nut" and not is_flip:
        for d in scored:
            if d["label"] != "metal_nut_scratch":
                continue
            bx = d["box"]
            ax1 = max(0, min(aw - 1, int(bx[0] / w_img * aw)))
            ay1 = max(0, min(ah - 1, int(bx[1] / h_img * ah)))
            ax2 = max(ax1 + 1, min(aw, int(math.ceil(bx[2] / w_img * aw))))
            ay2 = max(ay1 + 1, min(ah, int(math.ceil(bx[3] / h_img * ah))))
            cp = info["coat_strip"][ay1:ay2, ax1:ax2]
            hp = info["bevel_hat"][ay1:ay2, ax1:ax2]
            c95 = float(np.percentile(cp, 95)) if cp.size else 0.0
            c50 = float(np.percentile(cp, 50)) if cp.size else 0.0
            h99 = float(np.percentile(hp, 99)) if hp.size else 0.0
            sc_cur = d["score"]
            nsc95 = float(np.percentile(info["nospec_coat"][ay1:ay2, ax1:ax2], 95)) if cp.size else 0.0
            spf = float(info["spec_glare"][ay1:ay2, ax1:ax2].mean()) if cp.size else 0.0
            ov_col = max((b["score"] for b in scored if b["label"] == "metal_nut_color" and iou(b["box"], bx) >= 0.50), default=0.0)
            ov_bnt = max((b["score"] for b in scored if b["label"] == "metal_nut_bent" and iou(b["box"], bx) >= 0.45), default=0.0)
            ov_b_raw = max((b.get("orig_sc", b["score"]) for b in scored if b["label"] == "metal_nut_bent" and iou(b["box"], bx) >= 0.45), default=0.0)
            has_clean_sc = any(
                b["label"] == "metal_nut_scratch" and b.get("orig_sc", b["score"]) >= 0.12
                and max((z.get("orig_sc", z["score"]) for z in scored if z["label"] == "metal_nut_bent" and iou(z["box"], b["box"]) >= 0.45), default=0.0) < 0.05
                for b in scored
            )
            has_pb = any(b["label"] == "metal_nut_bent" and b["score"] >= THRESHOLD["metal_nut_bent"] for b in scored)
            if spf >= 0.20 and nsc95 < 14.0:
                d["score"] = round(sc_cur * 0.45, 4)
            elif ov_b_raw >= d.get("orig_sc", sc_cur) * 0.92 and nsc95 < 20.0 and d.get("orig_sc", sc_cur) < 0.14 and not (has_clean_sc and not has_pb and h99 >= 70.0):
                d["score"] = round(sc_cur * 0.25, 4)
            elif ov_b_raw >= d.get("orig_sc", sc_cur) * 0.92 and nsc95 < 5.0 and h99 < 60.0:
                d["score"] = round(sc_cur * 0.25, 4)
            elif ov_bnt > d.get("orig_sc", sc_cur) and nsc95 < 14.0 and d.get("orig_sc", sc_cur) < 0.105 and not (has_clean_sc and not has_pb):
                d["score"] = round(sc_cur * 0.45, 4)
            elif 0.020 <= sc_cur < THRESHOLD["metal_nut_scratch"] and nsc95 >= 20.0 and h99 <= 40.0 and spf <= 0.04 and ov_col < 0.08 and d["_sz"] >= 0.03:
                d["score"] = round(max(THRESHOLD["metal_nut_scratch"] + 0.005, min(0.98, sc_cur * 2.5)), 4)
            elif 0.060 <= sc_cur < THRESHOLD["metal_nut_scratch"] and ov_b_raw < sc_cur * 0.85 and c95 >= 20.0 and nsc95 >= 7.0 and c50 <= 9.5 and h99 <= 64.0 and spf <= 0.10:
                d["score"] = round(min(0.98, sc_cur * 1.35), 4)
            elif sc_cur >= THRESHOLD["metal_nut_scratch"] and (
                (sc_cur < 0.080 and c95 < 15.0)
                or (sc_cur < 0.105 and h99 >= 72.0 and not (has_clean_sc and not has_pb))
                or (sc_cur < 0.100 and d["_sz"] >= 0.075 and c95 < 22.0 and nsc95 < 10.0)
                or (sc_cur < 0.120 and d["_sz"] >= 0.065 and c95 >= 24.0 and nsc95 <= 6.8 and h99 < 60.0)
            ):
                d["score"] = round(sc_cur * 0.55, 4)

    # ขวดแตก/บิ่น: ใช้แถบปากขวดที่คลี่เป็นหลักฐานเลือกกรอบ OWLv2 เดิมที่ตรงบริเวณแตกที่สุด
    if part == "bottle":
        is_cavity_dirty = (info["inner_p98"] >= 42.0) or (info["protrude_frac"] > 0.002)
        rim_px, rim_bins, rim_roi = info["rim_hot_px"], info["rim_hot_bins"], info["rim_region_roi"]
        owl_s = raw_max.get("bottle_broken_small", 0.0)
        owl_c = raw_max.get("bottle_contamination", 0.0)
        owl_l = raw_max.get("bottle_broken_large", 0.0)

        has_pass_small_pre = any(d["label"] == "bottle_broken_small" and d["score"] >= THRESHOLD["bottle_broken_small"] for d in scored)
        single_side_small = (info["rim_opp_pairs"] == 0 and has_pass_small_pre and owl_s >= 0.12 and owl_l < 0.20)
        is_wide_break = ((rim_px >= 380 and rim_bins >= 8) or (rim_px >= 260 and rim_bins >= 10)) and not single_side_small
        if (rim_roi is not None) and is_wide_break and ((not is_cavity_dirty) or (rim_px >= 1200) or (rim_bins >= 10 and owl_l >= owl_c + 0.05)):
            if not any(d["label"] == "bottle_broken_large" and d["score"] >= THRESHOLD["bottle_broken_large"] for d in scored):
                sel_bl = _select_owl_box_by_iou(detections, "bottle_broken_large", rim_roi)
                if sel_bl is not None:
                    scored = [d for d in scored if d["label"] != "bottle_broken_large"]
                    scored.append({"label": "bottle_broken_large", "score": 0.28, "box": sel_bl, "_sz": 0.35})

        rc_list = info["rim_comp_rois"]
        is_multi_sig = (info["rim_opp_pairs"] >= 1) and len(rc_list) >= 2 and rc_list[1][0] >= 0.35 * rc_list[0][0]
        if (rim_roi is not None) and (not is_cavity_dirty) and (rim_px >= 380) and (rim_bins >= 6) and ((is_multi_sig and owl_l >= 0.12 and owl_l >= owl_s - 0.04) or (owl_l >= 0.145 and owl_l >= owl_s - 0.01)):
            if not any(d["label"] == "bottle_broken_large" and d["score"] >= THRESHOLD["bottle_broken_large"] for d in scored):
                if is_multi_sig:
                    sig_cs = [rc[3] for rc in rc_list if rc[0] >= 0.35 * rc_list[0][0]]
                    sig_roi = [min(c[0] for c in sig_cs), min(c[1] for c in sig_cs), max(c[2] for c in sig_cs), max(c[3] for c in sig_cs)]
                    sel_bl2 = _select_owl_box_by_iou(detections, "bottle_broken_large", sig_roi, min_iou=0.25)
                    if sel_bl2 is not None:
                        scored = [d for d in scored if not (d["label"] == "bottle_broken_small" and iou(d["box"], sel_bl2) >= 0.30)]
                        scored.append({"label": "bottle_broken_large", "score": 0.31, "orig_sc": owl_l, "box": sel_bl2, "_sz": 0.30})
                else:
                    sel_bl2 = _select_owl_box_by_iou(detections, "bottle_broken_large", rim_roi)
                    if sel_bl2 is not None and any(d["label"] == "bottle_broken_small" and d["_sz"] < 0.014 and d["score"] >= THRESHOLD["bottle_broken_small"] for d in scored):
                        scored = [d for d in scored if not (d["label"] == "bottle_broken_small" and d["_sz"] < 0.014)]
                        scored.append({"label": "bottle_broken_large", "score": 0.27, "orig_sc": owl_l, "box": sel_bl2, "_sz": 0.30})
        has_pass_large = any(d["label"] == "bottle_broken_large" and d["score"] >= THRESHOLD["bottle_broken_large"] for d in scored)
        if (not is_cavity_dirty) and info["rim_hot_bins"] <= 7:
            bs_pass = [d for d in scored if d["label"] == "bottle_broken_small" and d["score"] >= THRESHOLD["bottle_broken_small"]]
            bs_out_cands = [
                d for d in scored
                if d["label"] == "bottle_broken_small"
                and (
                    (d["_sz"] <= 0.08 and d.get("orig_sc", d["score"]) >= 0.085)
                    or (info["rim_opp_pairs"] == 0 and d["_sz"] <= 0.22 and d.get("orig_sc", d["score"]) >= 0.050)
                )
            ]
            if bs_pass and bs_out_cands:
                hot20_b = (amap >= 20.0).astype(np.float32)
                for sm in bs_pass:
                    sm_p = _scaled_slice(hot20_b, sm["box"], w_img, h_img)
                    sm_h20 = float(sm_p.sum()) if sm_p is not None else 0.0
                    for lg in bs_out_cands:
                        if _contain_frac(sm["box"], lg["box"]) < 0.65:
                            continue
                        lg_p = _scaled_slice(hot20_b, lg["box"], w_img, h_img)
                        if lg_p is None:
                            continue
                        lg_h20 = float(lg_p.sum())
                        aj_lg = _scaled_pct(info["cart_aj"], lg["box"], w_img, h_img, 99)
                        compact_ext = (lg["_sz"] <= 0.08 and lg["_sz"] > sm["_sz"] * 1.4 and lg["_sz"] <= sm["_sz"] * 3.0 and aj_lg >= 46.0 and lg_h20 >= sm_h20)
                        quad_ext = (info["rim_opp_pairs"] == 0 and sm.get("orig_sc", sm["score"]) < 0.20 and lg["_sz"] > sm["_sz"] * 2.5 and lg["_sz"] <= 0.22 and lg.get("orig_sc", lg["score"]) >= 0.050 and aj_lg >= 46.0 and lg_h20 >= 2.0 * sm_h20 and float(lg_p.mean()) >= 0.20)
                        if compact_ext or quad_ext:
                            lg["score"] = round(max(lg["score"], sm["score"] + 0.01), 4)
                            sm["score"] = round(sm["score"] * 0.25, 4)

        has_pass_small = any(d["label"] == "bottle_broken_small" and d["score"] >= THRESHOLD["bottle_broken_small"] for d in scored)
        if (not is_cavity_dirty) and (not has_pass_large) and (not has_pass_small) and (rim_px >= 330) and (rim_bins <= 7) and (owl_s >= owl_c) and info["rim_comp_rois"]:
            top_roi = info["rim_comp_rois"][0][3]
            # เลือกกรอบ OWLv2 เดิมที่คะแนนสูงสุดซึ่งทับหรือคลุมบริเวณบิ่นเด่น (ไม่สร้างกรอบใหม่)
            best_bs = None
            for d in sorted(scored, key=lambda x: x["score"], reverse=True):
                if d["label"] == "bottle_broken_small" and (iou(d["box"], top_roi) >= 0.25 or _contain_frac(top_roi, d["box"]) >= 0.65):
                    best_bs = d
                    break
            if best_bs is not None:
                best_bs["score"] = round(max(best_bs["score"], 0.26), 4)
            else:
                sel_bs = _select_owl_box_by_iou(detections, "bottle_broken_small", top_roi)
                if sel_bs is not None:
                    scored.append({"label": "bottle_broken_small", "score": 0.26, "box": sel_bs, "_sz": 0.08})

    # เฮเซลนัท: เลือกกรอบ OWLv2 เดิมสำหรับหลุมเดี่ยวและรอยร้าวโดยกันหลุมกลมเด่นไม่ให้ปนกับรอยร้าว
    if part == "hazelnut":
        has_print = total_white >= 350 or any(d["label"] == "hazelnut_print" and d["score"] >= THRESHOLD["hazelnut_print"] for d in scored)
        has_cut = any(d["label"] == "hazelnut_cut" and d["score"] >= THRESHOLD["hazelnut_cut"] for d in scored)
        has_hole = any(d["label"] == "hazelnut_hole" and d["score"] >= THRESHOLD["hazelnut_hole"] for d in scored)

        if (not has_print) and (not has_cut) and (not has_hole) and info["hot20_px"] < 1950 and hole_blobs:
            a0_p, ar_r, fill, pk_d, h_roi = hole_blobs[0]
            a1_p = hole_blobs[1][0] if len(hole_blobs) >= 2 else 0
            is_single_p = (len(hole_blobs) == 1)
            is_dom_p = (a0_p >= 5.0 * max(a1_p, 1))
            if (is_single_p or is_dom_p) and fill >= 0.40 and ar_r <= 1.80 and pk_d >= 55.0:
                # เรียงตามคะแนนดิบของ OWLv2 (ไม่ใช้คะแนนผสมที่เอียงหากรอบเล็ก) เพื่อไม่ให้ผลเปลี่ยนตามการหมุนภาพ
                best_hd = None
                for d in sorted(scored, key=lambda x: x.get("orig_sc", 0.0), reverse=True):
                    if d["label"] == "hazelnut_hole" and iou(d["box"], h_roi) >= 0.20:
                        if is_single_p or d.get("orig_sc", 0.0) >= 0.55:
                            best_hd = d
                            break
                if best_hd is not None:
                    best_hd["score"] = round(max(best_hd["score"], 0.84), 4)

        # แบบจำลอง หลุมดำ + วงเปลือกแตก (Pit-plus-Halo) สำหรับรูขนาดใหญ่ที่ล้อมด้วยรอยเปลือกยุบ
        raw_h_max = raw_max.get("hazelnut_hole", 0.0)
        if (not has_print) and (not has_cut) and info["hot20_px"] < 1950 and info["total_dark_hole"] >= 35.0 and (0.34 <= raw_h_max <= 0.48):
            # ตรวจว่ามีกรอบ OWLv2 ขนาดกลาง-ใหญ่ที่คลุมทั้งหลุมดำ (dcov) และวงเปลือกผิดปกติ (hcov)
            tot_dh = max(info["total_dark_hole"], 1e-6)
            h18_map = (amap >= 18.0).astype(np.float32)
            tot_h18 = max(float(h18_map.sum()), 1e-6)
            best_halo_sc, best_halo_bx = 0.0, None
            for d in detections:
                if d["label"] != "hazelnut_hole" or d["score"] < 0.06:
                    continue
                bx = d["box"]
                sz_h = ((bx[2] - bx[0]) * (bx[3] - bx[1])) / (w_img * h_img)
                if not (0.05 <= sz_h <= 0.18):
                    continue
                ax1 = max(0, min(aw - 1, int(bx[0] / w_img * aw)))
                ay1 = max(0, min(ah - 1, int(bx[1] / h_img * ah)))
                ax2 = max(ax1 + 1, min(aw, int(math.ceil(bx[2] / w_img * aw))))
                ay2 = max(ay1 + 1, min(ah, int(math.ceil(bx[3] / h_img * ah))))
                dcov = float(info["dark_hole_map"][ay1:ay2, ax1:ax2].sum()) / tot_dh
                hcov = float(h18_map[ay1:ay2, ax1:ax2].sum()) / tot_h18
                if dcov >= 0.9 and hcov >= 0.4:
                    rk = 0.55 * min(1.0, float(d["score"]) / 0.15) + 0.45 * hcov
                    if rk > best_halo_sc:
                        best_halo_sc, best_halo_bx = rk, list(bx)
            if best_halo_bx is not None:
                # แทนที่เฉพาะเมื่อยังไม่มีกรอบรูใหญ่ หรือกรอบที่ผ่านอยู่มีขนาดเล็กเฉพาะแกนหลุม (<0.025)
                cur_pass_h = [d for d in scored if d["label"] == "hazelnut_hole" and d["score"] >= THRESHOLD["hazelnut_hole"]]
                if (not cur_pass_h) or all(d["_sz"] < 0.025 for d in cur_pass_h):
                    scored = [d for d in scored if d["label"] != "hazelnut_hole"]
                    scored.append({"label": "hazelnut_hole", "score": 0.86, "orig_sc": 0.10, "box": best_halo_bx, "_sz": 0.10})

        has_hole = any(d["label"] == "hazelnut_hole" and d["score"] >= THRESHOLD["hazelnut_hole"] for d in scored)
        is_dom_round_pit = False
        if hole_blobs:
            a0_h, ar0_h, fl0_h, pk0_h, _ = hole_blobs[0]
            a1_h = hole_blobs[1][0] if len(hole_blobs) >= 2 else 0
            if (a0_h >= 5.0 * max(a1_h, 1)) and fl0_h >= 0.40 and ar0_h <= 1.80 and pk0_h >= 55.0:
                is_dom_round_pit = True

        crack_roi = info["crack_region_roi"]
        if (not has_print) and (not has_cut) and (not has_hole) and (not is_dom_round_pit) and crack_roi is not None:
            cr_bin = (amap >= 18.0).astype(np.float32)
            if info["hot20_px"] >= 1950:
                if info["frangi_p995"] >= 75.0 and info["frangi_roi"] is not None:
                    fv_u8 = (info["frangi_map"] >= 10.0).astype(np.uint8)
                    fv_bin0 = fv_u8.astype(np.float32)
                    tot_f0 = max(float(fv_bin0.sum()), 1.0)
                    nf_c, flab_c, fst_c, _ = cv2.connectedComponentsWithStats(fv_u8)
                    keep_k = [k for k in range(1, nf_c) if fst_c[k, 4] >= 0.30 * tot_f0]
                    ref_cr = info["frangi_roi"]
                    if keep_k:
                        xs_m = [fst_c[k, 0] for k in keep_k] + [fst_c[k, 0] + fst_c[k, 2] for k in keep_k]
                        ys_m = [fst_c[k, 1] for k in keep_k] + [fst_c[k, 1] + fst_c[k, 3] for k in keep_k]
                        ref_cr = [max(0.0, (min(xs_m) - 6) / aw * w_img), max(0.0, (min(ys_m) - 6) / ah * h_img),
                                  min(float(w_img), (max(xs_m) + 6) / aw * w_img), min(float(h_img), (max(ys_m) + 6) / ah * h_img)]
                    sel_cr = _select_owl_box_by_evidence(detections, "hazelnut_crack", ref_cr, fv_bin0, w_img, h_img, 0.25, 0.005, dens_w=0.35)
                    if sel_cr is None:
                        sel_cr = _select_owl_box_by_evidence(detections, "hazelnut_crack", info["frangi_roi"], fv_bin0, w_img, h_img, 0.20, 0.010, dens_w=0.25)
                    if sel_cr is None:
                        sel_cr = _select_owl_box_by_evidence(detections, "hazelnut_crack", crack_roi, cr_bin, w_img, h_img, 0.28, 0.010)
                else:
                    sel_cr = _select_owl_box_by_evidence(detections, "hazelnut_crack", crack_roi, cr_bin, w_img, h_img, 0.28, 0.010)
                if sel_cr is not None:
                    scored = [d for d in scored if d["label"] != "hazelnut_crack"]
                    scored.append({"label": "hazelnut_crack", "score": 0.55, "box": sel_cr, "_sz": 0.35})
            elif info["hot20_px"] >= 700 and info["img_score"] >= 30.0 and len(hole_blobs) >= 3:
                if not any(d["label"] == "hazelnut_crack" and d["score"] >= THRESHOLD["hazelnut_crack"] for d in scored):
                    sel_cr = _select_owl_box_by_evidence(detections, "hazelnut_crack", crack_roi, cr_bin, w_img, h_img, 0.28, 0.010)
                    if sel_cr is not None:
                        scored.append({"label": "hazelnut_crack", "score": 0.12, "box": sel_cr, "_sz": 0.20})
            # ร่องรอยร้าว Frangi 2D Hessian (ตรวจแยกเป็น if อิสระ ไม่ติด elif ของ hot20)
            if info["frangi_p995"] >= 75.0 and info["frangi_skel"] >= 45 and info["frangi_roi"] is not None:
                if not any(d["label"] == "hazelnut_crack" and d["score"] >= THRESHOLD["hazelnut_crack"] for d in scored):
                    fv_bin = (info["frangi_map"] >= 10.0).astype(np.float32)
                    sel_cr = _select_owl_box_by_evidence(detections, "hazelnut_crack", info["frangi_roi"], fv_bin, w_img, h_img, 0.15, 0.015)
                    if sel_cr is not None:
                        scored.append({"label": "hazelnut_crack", "score": 0.14, "orig_sc": 0.02, "box": sel_cr, "_sz": 0.25})
        # ฉันทามติข้ามคลาส (ตรวจจากคะแนนดิบ orig_sc): หากรอยร้าวและรูของ OWLv2 ซ้อนจุดเดียวกันแต่ไม่ใช่หลุมกลม
        if (not has_print) and (not has_cut) and (not has_hole) and (not is_dom_round_pit):
            if not any(d["label"] == "hazelnut_crack" and d["score"] >= THRESHOLD["hazelnut_crack"] for d in scored):
                strong_rej_holes = [d for d in detections if d["label"] == "hazelnut_hole" and d["score"] >= 0.45]
                if strong_rej_holes:
                    for d in sorted(scored, key=lambda x: x.get("orig_sc", 0.0), reverse=True):
                        if d["label"] == "hazelnut_crack" and d.get("orig_sc", 0.0) >= 0.022:
                            if any(iou(d["box"], h0["box"]) >= 0.50 for h0 in strong_rej_holes):
                                d["score"] = round(max(d["score"], 0.12), 4)
                                break

        raw_h_top = raw_max.get("hazelnut_hole", 0.0)
        raw_c_top = raw_max.get("hazelnut_cut", 0.0)
        has_crack_pass = any(d["label"] == "hazelnut_crack" and d["score"] >= THRESHOLD["hazelnut_crack"] for d in scored)
        if (not has_print) and (not has_crack_pass) and info["hot20_px"] < 1950 and raw_h_top >= 0.54 and (raw_h_top - raw_c_top) >= 0.15 and info["total_dark_hole"] >= 35.0:
            best_h_raw = max([d for d in scored if d["label"] == "hazelnut_hole"], key=lambda x: x.get("orig_sc", 0.0), default=None)
            if best_h_raw is not None and best_h_raw["_sz"] <= 0.15:
                scored = [d for d in scored if d["label"] != "hazelnut_cut" or iou(d["box"], best_h_raw["box"]) < 0.30]
                best_h_raw["score"] = round(max(best_h_raw["score"], 0.86), 4)

        # รอยบากจุดที่สอง (เส้นตรงสั้นขอบสว่างคม): ยืนยันด้วยความชัน Sobel สูงและความเป็นเส้นตรงเมื่อพบจุดแรกแล้ว
        pass_cuts = [d for d in scored if d["label"] == "hazelnut_cut" and d["score"] >= THRESHOLD["hazelnut_cut"]]
        if len(pass_cuts) == 1 and (not has_print):
            c0_bx = pass_cuts[0]["box"]
            for d in sorted(scored, key=lambda x: x.get("orig_sc", x["score"]), reverse=True):
                if d["label"] != "hazelnut_cut" or d["score"] >= THRESHOLD["hazelnut_cut"]:
                    continue
                if d.get("orig_sc", d["score"]) < 0.14 or not (0.002 <= d["_sz"] <= 0.03):
                    continue
                if iou(d["box"], c0_bx) >= 0.15:
                    continue
                bx = d["box"]
                ix1, iy1 = max(0, int(bx[0])), max(0, int(bx[1]))
                ix2, iy2 = min(w_img, int(math.ceil(bx[2]))), min(h_img, int(math.ceil(bx[3])))
                crop = gray_full[iy1:iy2, ix1:ix2]
                if crop.size >= 36:
                    gx_u = cv2.Sobel(crop, cv2.CV_32F, 1, 0, ksize=3)
                    gy_u = cv2.Sobel(crop, cv2.CV_32F, 0, 1, ksize=3)
                    gr95 = float(np.percentile(np.sqrt(gx_u * gx_u + gy_u * gy_u), 95))
                    jxx, jyy, jxy = float((gx_u * gx_u).mean()), float((gy_u * gy_u).mean()), float((gx_u * gy_u).mean())
                    coh_u = math.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy) / (jxx + jyy + 1e-4)
                    ctr_u = float(np.percentile(crop, 95) - np.percentile(crop, 10))
                    _e13 = cv2.erode(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
                    _ex1 = max(0, min(aw - 1, int(bx[0] / w_img * aw))); _ey1 = max(0, min(ah - 1, int(bx[1] / h_img * ah)))
                    _ex2 = max(_ex1 + 1, min(aw, int(math.ceil(bx[2] / w_img * aw)))); _ey2 = max(_ey1 + 1, min(ah, int(math.ceil(bx[3] / h_img * ah))))
                    if gr95 >= 140.0 and coh_u >= 0.4 and ctr_u >= 65.0 and float(_e13[_ey1:_ey2, _ex1:_ex2].mean()) < 0.65:
                        d["score"] = round(max(d["score"], THRESHOLD["hazelnut_cut"] + 0.02), 4)
                        break

    # น็อตโลหะ: ตัดสินระหว่างคราบสี/หมึกมืดกับรอยขีดเมื่อซ้อนบนตำแหน่งเดียวกัน (คงการระงับจากแสงสะท้อนเดิม)
    if part == "metal_nut" and not is_flip:
        has_bent_strong = (info["clean_s_peak"] >= 50.0) or any(d["label"] == "metal_nut_bent" and d["score"] >= THRESHOLD["metal_nut_bent"] for d in scored)
        col_cands = [
            d for d in scored
            if d["label"] == "metal_nut_color"
            and (d["score"] >= THRESHOLD["metal_nut_color"]
                 or (not has_bent_strong and d.get("orig_sc", d["score"]) >= 0.105 and list(d["box"]) not in _refl_boxes))
        ]
        for sc_d in scored:
            if sc_d["label"] != "metal_nut_scratch":
                continue
            for co_d in col_cands:
                if iou(sc_d["box"], co_d["box"]) >= 0.50:
                    bx = co_d["box"]
                    dk99 = _scaled_pct(info["dark_ink_map"], bx, w_img, h_img, 99)
                    cd98 = _scaled_pct(info["chroma_dev"], bx, w_img, h_img, 98)
                    if dk99 >= 40.0 or cd98 >= 9.0 or ((not has_bent_strong) and co_d["score"] >= 0.14 and list(co_d["box"]) not in _refl_boxes):
                        sc_d["score"] = round(sc_d["score"] * 0.25, 4)
                        co_d["score"] = round(max(co_d["score"], 0.28), 4)
                        break
        if (not has_bent_strong) and not any(d["label"] == "metal_nut_color" and d["score"] >= THRESHOLD["metal_nut_color"] and list(d["box"]) not in _refl_boxes for d in scored):
            for co_d in col_cands:
                if list(co_d["box"]) in _refl_boxes:
                    continue
                dk99 = _scaled_pct(info["dark_ink_map"], co_d["box"], w_img, h_img, 99)
                if dk99 >= 42.0:
                    co_d["score"] = round(max(co_d["score"], 0.28), 4)
                    break

    # กรอบสีที่เป็นแสงสะท้อนบนผิวเอียง: ใช้ตัดสินกับรอยขีดที่ทับตำแหน่งเดียวกันแล้ว (แสงสะท้อนอธิบายทั้งสองคำตอบ) จากนั้นไม่ส่งออกเป็นคราบสี
    if _refl_boxes:
        scored = [d for d in scored if not (d["label"] == "metal_nut_color" and list(d["box"]) in _refl_boxes)]
    if part == "metal_nut" and not is_flip:
        _pass_bents = [d for d in scored if d["label"] == "metal_nut_bent" and d["score"] >= THRESHOLD["metal_nut_bent"]]
        if _pass_bents:
            if not _tint:
                _tint.update(_tint_maps(image, mask, w_img, h_img))
            _keep_col = []
            for d in scored:
                if d["label"] == "metal_nut_color":
                    _bv = next((b for b in _pass_bents if iou(d["box"], b["box"]) >= 0.50 and b["score"] > d["score"]), None)
                    if _bv is not None and _tint.get("ok", False):
                        _x1, _y1 = max(0, int(d["box"][0])), max(0, int(d["box"][1]))
                        _x2, _y2 = min(w_img, int(math.ceil(d["box"][2]))), min(h_img, int(math.ceil(d["box"][3])))
                        _mb = _tint["mf"][_y1:_y2, _x1:_x2] > 0
                        if _mb.sum() >= 30:
                            _vc = _tint["dch"][_y1:_y2, _x1:_x2][_mb]
                            _c995 = float(np.percentile(_vc, 99.5))
                            _f12 = float((_vc >= 12.0).mean())
                            _dk99 = _scaled_pct(info["dark_ink_map"], d["box"], w_img, h_img, 99)
                            if _c995 < 14.0 and _f12 < 0.02 and _dk99 < 42.0:
                                continue
                _keep_col.append(d)
            scored = _keep_col

    # ตัดสินระหว่างขางอและรอยขีดบนขางอ
    if part == "metal_nut" and not is_flip:
        _gb_check = [b for b in info["bent_rois"] if b[0] >= 70.0 and 80 <= b[1] <= 1200 and b[2] < 10.0]
        _pb_check = [d for d in scored if d["label"] == "metal_nut_bent" and d["score"] >= THRESHOLD["metal_nut_bent"]]
        _has_clean_sc = any(
            b["label"] == "metal_nut_scratch" and b.get("orig_sc", b["score"]) >= 0.12
            and max((z.get("orig_sc", z["score"]) for z in scored if z["label"] == "metal_nut_bent" and iou(z["box"], b["box"]) >= 0.45), default=0.0) < 0.05
            for b in scored
        )
        for sc_d in scored:
            if sc_d["label"] != "metal_nut_scratch" or sc_d["score"] < THRESHOLD["metal_nut_scratch"]:
                continue
            bx = sc_d["box"]
            nsc95_s = _scaled_pct(info["nospec_coat"], bx, w_img, h_img, 95)
            hit_gb = any(iou(bx, b[3]) >= 0.25 for b in _gb_check)
            hit_pb = any(iou(bx, pb["box"]) >= 0.15 for pb in _pb_check)
            if _has_clean_sc and not _pb_check:
                continue
            if hit_pb and nsc95_s < 25.0:
                sc_d["score"] = round(sc_d["score"] * 0.10, 4)
            elif hit_gb and nsc95_s < 18.0:
                sc_d["score"] = round(sc_d["score"] * 0.25, 4)

    # น็อตขางอ: ใช้หลักฐานเงาร่างไม่สมมาตร 4 ทิศเลือกกรอบ OWLv2 เดิมที่ตรงกับขางอ
    if part == "metal_nut" and not is_flip:
        good_bent = [b for b in info["bent_rois"] if b[0] >= 70.0 and 80 <= b[1] <= 1200 and b[2] < 10.0]
        if good_bent:
            pk, ar_k, c95_b, bent_roi = good_bent[0]
            has_pass_bent = any(d["label"] == "metal_nut_bent" and d["score"] >= THRESHOLD["metal_nut_bent"] for d in scored)
            best_bent_iou = max((iou(d["box"], bent_roi) for d in detections if d["label"] == "metal_nut_bent"), default=0.0)
            strong_bend_match = (pk >= 80.0 and ar_k >= 130 and c95_b < 8.0 and best_bent_iou >= 0.35)
            sc_lim = THRESHOLD["metal_nut_scratch"] * (1.55 if strong_bend_match else 1.15)
            co_lim = THRESHOLD["metal_nut_color"] * (1.40 if strong_bend_match else 1.15)
            has_strong_other = any(
                (d["label"] == "metal_nut_color" and d["score"] >= co_lim)
                or (d["label"] == "metal_nut_scratch" and d["score"] >= sc_lim)
                for d in scored
            )
            if (not has_pass_bent) and (not has_strong_other) and ((pk >= 80.0 and ar_k >= 140) or raw_max.get("metal_nut_bent", 0.0) >= 0.06):
                # เลือกกรอบ OWLv2 เดิมสำหรับขางอที่ทับบริเวณผิดรูปมากที่สุด (ไม่สร้างกรอบใหม่)
                best_bd, best_bi = None, 0.25
                for d in scored:
                    if d["label"] == "metal_nut_bent":
                        iv = iou(d["box"], bent_roi)
                        if iv >= best_bi:
                            best_bi, best_bd = iv, d
                if best_bd is not None:
                    best_bd["score"] = round(max(best_bd["score"], 0.28), 4)
                else:
                    sel_b = _select_owl_box_by_iou(detections, "metal_nut_bent", bent_roi)
                    if sel_b is not None:
                        scored.append({"label": "metal_nut_bent", "score": 0.28, "box": sel_b, "_sz": 0.08})

    scored = [d for d in scored if d["box"] is not None]
    # ตัดกรอบที่คะแนนไม่ถึงเกณฑ์ และเก็บเฉพาะแบบที่คะแนนใกล้แบบที่ชนะ
    # ขวดที่ไม่มีหลักฐานแตกที่ปาก และไม่มีกรอบใดผ่าน: ถ้า OWLv2 มั่นใจเรื่องสิ่งปนเปื้อนสูงพอ ให้เก็บกรอบนั้น
    if part == "bottle" and info["rim_score"] < 40.0 and not any(d["score"] >= THRESHOLD[d["label"]] for d in scored):
        _cc = [d for d in detections if d["label"] == "bottle_contamination"
               and SIZE_BOUNDS["bottle_contamination"][0] <= ((d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])) / (w_img * h_img) <= SIZE_BOUNDS["bottle_contamination"][1]]
        if _cc:
            _top = max(_cc, key=lambda d: d["score"])
            if _top["score"] >= 0.075:
                scored.append({"label": "bottle_contamination", "score": THRESHOLD["bottle_contamination"] + 0.01, "box": list(_top["box"]), "_sz": 0.05})
    # ขวดปากบิ่นขอบใน/รอยแตกตัดขวางวงแหวน (|g_t| > |g_r| ความละเอียดเต็ม): กู้กรณีโพรงสะอาดและยังไม่มีกรอบผ่าน
    if part == "bottle" and not any(d["score"] >= THRESHOLD[d["label"]] for d in scored):
        _is_dirty_b = (info["inner_p98"] >= 42.0) or (info["protrude_frac"] > 0.002)
        if not _is_dirty_b:
            _btan = _bottle_tan_maps(image, info)
            _best_tan = None
            for d in detections:
                if d["label"] != "bottle_broken_small" or d["score"] < 0.040:
                    continue
                _bx = d["box"]
                _sz = ((_bx[2] - _bx[0]) * (_bx[3] - _bx[1])) / (w_img * h_img)
                if not (0.005 <= _sz <= 0.15):
                    continue
                _r_rel = math.hypot((_bx[0] + _bx[2]) / (2.0 * w_img) - info["cx"], (_bx[1] + _bx[3]) / (2.0 * h_img) - info["cy"]) / max(info["rad"], 1e-6)
                if _r_rel < 0.25:
                    continue
                _x1, _y1 = max(0, int(_bx[0])), max(0, int(_bx[1]))
                _x2, _y2 = min(w_img, int(math.ceil(_bx[2]))), min(h_img, int(math.ceil(_bx[3])))
                if _x2 <= _x1 or _y2 <= _y1:
                    continue
                _e1p = _btan["e1"][_y1:_y2, _x1:_x2]
                _em1p = _btan["em1"][_y1:_y2, _x1:_x2]
                _gtp = _btan["g_tan"][_y1:_y2, _x1:_x2]
                _grp = _btan["g_rad"][_y1:_y2, _x1:_x2]
                _e1s = float(_e1p[_e1p >= 50.0].sum()) / 1000.0
                _em1s = float(_em1p[_em1p >= 35.0].sum()) / 1000.0
                _gtr = float(np.percentile(_gtp, 99) / (np.percentile(_grp, 95) + 1.0))
                if _e1s >= 26.0 and _em1s >= 14.5 and _gtr >= 1.15:
                    _rk = _e1s * min(_gtr, 2.5)
                    if _best_tan is None or _rk > _best_tan[0]:
                        _best_tan = (_rk, list(_bx), _sz)
            if _best_tan is not None:
                scored.append({"label": "bottle_broken_small", "score": round(THRESHOLD["bottle_broken_small"] + 0.02, 4), "box": _best_tan[1], "_sz": _best_tan[2]})
    # รอยบิ่นจิ๋วจุดที่ 2 บนขอบปากขวด: เส้นรอยร้าวแนวรัศมีตัดขวางวงแหวน (|g_t| > |g_r| หนาแน่นเฉพาะจุดที่ความละเอียดเต็ม)
    if part == "bottle":
        _pass_bs = [d for d in scored if d["label"] == "bottle_broken_small" and d["score"] >= THRESHOLD["bottle_broken_small"]]
        _has_other_b = any(d["label"] != "bottle_broken_small" and d["score"] >= THRESHOLD[d["label"]] for d in scored)
        _is_dirty_b2 = (info["inner_p98"] >= 42.0) or (info["protrude_frac"] > 0.002)
        if _pass_bs and (not _has_other_b) and (not _is_dirty_b2):
            _btan2 = _bottle_tan_maps(image, info)
            _best_nick = None
            for d in detections:
                if d["label"] != "bottle_broken_small" or d["score"] < 0.030:
                    continue
                _bx = d["box"]
                if any(iou(_bx, p["box"]) >= 0.15 or _contain_frac(_bx, p["box"]) >= 0.50 or _contain_frac(p["box"], _bx) >= 0.50 for p in _pass_bs):
                    continue
                _sz = ((_bx[2] - _bx[0]) * (_bx[3] - _bx[1])) / (w_img * h_img)
                if not (0.0005 <= _sz <= 0.0030):
                    continue
                _r_rel = math.hypot((_bx[0] + _bx[2]) / (2.0 * w_img) - info["cx"], (_bx[1] + _bx[3]) / (2.0 * h_img) - info["cy"]) / max(info["rad"], 1e-6)
                if not (0.45 <= _r_rel <= 0.95):
                    continue
                _x1, _y1 = max(0, int(_bx[0])), max(0, int(_bx[1]))
                _x2, _y2 = min(w_img, int(math.ceil(_bx[2]))), min(h_img, int(math.ceil(_bx[3])))
                if _x2 <= _x1 or _y2 <= _y1:
                    continue
                _e12p = _btan2["e12"][_y1:_y2, _x1:_x2]
                _em1p = _btan2["em1"][_y1:_y2, _x1:_x2]
                _gtp = _btan2["g_tan"][_y1:_y2, _x1:_x2]
                _grp = _btan2["g_rad"][_y1:_y2, _x1:_x2]
                _f12 = float((_e12p >= 25.0).mean())
                _fm1 = float((_em1p >= 20.0).mean())
                _gtgr = float(np.percentile(_gtp, 98) / (np.percentile(_grp, 95) + 1.0))
                if _f12 >= 0.110 and _fm1 >= 0.085 and _gtgr >= 0.93:
                    _rk2 = _f12 * _gtgr
                    if _best_nick is None or _rk2 > _best_nick[0]:
                        _best_nick = (_rk2, list(_bx), _sz)
            if _best_nick is not None:
                scored.append({"label": "bottle_broken_small", "score": round(THRESHOLD["bottle_broken_small"] + 0.02, 4), "box": _best_nick[1], "_sz": _best_nick[2]})
    # คราบสี/หมึกบนน็อต: จุดหมึกเล็กมากจนภาพย่อ 256px เกลี่ยหาย จึงวัดที่ความละเอียดเต็ม (สีเบี่ยงจากเนื้อเหล็ก หรือเส้นมืดขอบคม)
    if part == "metal_nut" and not is_flip and not any(d["score"] >= THRESHOLD[d["label"]] for d in scored):
        _mf = cv2.erode(cv2.resize(mask.astype(np.uint8), (w_img, h_img), interpolation=cv2.INTER_NEAREST), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        if _mf.sum() > 1000:
            _lf = cv2.cvtColor(cv2.GaussianBlur(image, (0, 0), 1.0), cv2.COLOR_RGB2LAB).astype(np.float32)
            _mL, _ma, _mb = [float(np.median(_lf[:, :, k][_mf > 0])) for k in range(3)]
            _dch = np.sqrt((_lf[:, :, 1] - _ma) ** 2 + (_lf[:, :, 2] - _mb) ** 2)
            _dk = np.maximum(0.0, _mL - _lf[:, :, 0])
            _lp = np.abs(cv2.Laplacian(cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.0), cv2.CV_32F))
            _best = None
            for d in scored:
                if d["label"] != "metal_nut_color" or d.get("orig_sc", d["score"]) < 0.045:
                    continue
                _x1, _y1, _x2, _y2 = [int(v) for v in d["box"]]
                _mb_ = _mf[_y1:_y2, _x1:_x2] > 0
                if _mb_.sum() < 50:
                    continue
                _c995 = float(np.percentile(_dch[_y1:_y2, _x1:_x2][_mb_], 99.5))
                _hf = float(((_dk[_y1:_y2, _x1:_x2] > 30) & (_lp[_y1:_y2, _x1:_x2] > 6))[_mb_].mean())
                if (_c995 >= 25.0 or _hf >= 0.075) and (_best is None or d.get("orig_sc", 0) > _best.get("orig_sc", 0)):
                    _best = d
            if _best is not None:
                _best["score"] = round(max(_best["score"], THRESHOLD["metal_nut_color"] + 0.01), 4)
    keep = [{"label": d["label"], "score": d["score"], "box": d["box"]} for d in scored if d["score"] >= THRESHOLD[d["label"]]]
    if keep:
        best_s = {}
        for d in keep:
            if d["score"] > best_s.get(d["label"], 0.0):
                best_s[d["label"]] = d["score"]
        top_s = max(best_s.values())
        allowed = {lbl for lbl, s in best_s.items() if s >= SOFT_ONE_CLASS * top_s}
        keep = [d for d in keep if d["label"] in allowed]
        keep.sort(key=lambda d: d["score"], reverse=True)

    # ลดกรอบซ้อนทับในแบบเดียวกัน และจำกัดจำนวนกรอบต่อแบบ
    final, counts = [], {}
    for d in keep:
        if any(k["label"] == d["label"] and (iou(d["box"], k["box"]) > OVERLAP or (d["label"] == "bottle_broken_small" and _contain_frac(d["box"], k["box"]) >= 0.85)) for k in final):
            continue
        c = d["label"]
        lim = MAX_PER_CLASS_MAP.get(c, 2)
        if counts.get(c, 0) >= lim:
            continue
        counts[c] = counts.get(c, 0) + 1
        final.append(d)
    # ปากขวดหนึ่งใบมีรอยแตกจุดเดียว: ถ้ามีกรอบบิ่นเล็กอยู่ข้างในกรอบแตกใหญ่ กรอบใหญ่ไม่ได้บอกตำแหน่งเพิ่ม ให้ทิ้งกรอบใหญ่
    _sm = [d for d in final if d["label"] == "bottle_broken_small"]
    final = [d for d in final if not (d["label"] == "bottle_broken_large" and any(_contain_frac(s["box"], d["box"]) >= 0.85 for s in _sm))]
    return final[:MAX_BOXES]


def my_filter(image, detections):
    """คืนเฉพาะกรอบเดิมจาก OWLv2 (ป้าย พิกัด และคะแนนเดิมของ OWLv2 ครบทุกช่องโดยไม่แก้ไข)"""
    selected = _rank_owl_candidates(image, detections)
    _ha, _wa = image.shape[:2]
    for _k, _d in enumerate(selected):
        if _d["label"] != "hazelnut_hole":
            continue
        _sc0 = max((o["score"] for o in detections if o["label"] == "hazelnut_hole" and list(o["box"]) == list(_d["box"])), default=0.0)
        _big = [o for o in detections if o["label"] == "hazelnut_hole" and list(o["box"]) != list(_d["box"])
                and _contain_frac(_d["box"], o["box"]) >= 0.90 and o["score"] >= 0.9 * _sc0
                and ((o["box"][2] - o["box"][0]) * (o["box"][3] - o["box"][1])) / max(_wa * _ha, 1) <= 0.22]
        if _big:
            _o = max(_big, key=lambda o: o["score"])
            selected[_k] = dict(_d, box=list(_o["box"]))
    out = []
    used = set()
    for d in selected:
        same = [
            (idx, o)
            for idx, o in enumerate(detections)
            if idx not in used and o["label"] == d["label"] and list(o["box"]) == list(d["box"])
        ]
        if same:
            best_idx, best_o = max(same, key=lambda pair: pair[1]["score"])
            used.add(best_idx)
            out.append({
                "label": best_o["label"],
                "score": best_o["score"],
                "box": list(best_o["box"]),
            })
    out.sort(key=lambda x: x["score"], reverse=True)
    return out


def my_draw(image, found, answers):
    img = image.copy()
    h, w = img.shape[:2]
    F = cv2.FONT_HERSHEY_SIMPLEX
    t = max(2, h // 300)

    for a in answers:
        x1, y1, x2, y2 = map(int, a["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), t + 2)
        cv2.rectangle(img, (x1, y1), (x2, y2), (40, 200, 120), t)

    for d in found:
        x1, y1, x2, y2 = map(int, d["box"])
        color = (255, 140, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, t + 1)
        short = d["label"].split("_")[-1]
        text = f"{short} {d['score']:.2f}"
        scale = max(0.5, t / 3.0)
        (tw, th), _ = cv2.getTextSize(text, F, scale, max(1, t // 2))
        ty = max(th + 8, y1)
        cv2.rectangle(img, (x1, ty - th - 8), (x1 + tw + 8, ty), color, -1)
        cv2.putText(img, text, (x1 + 4, ty - 4), F, scale, (0, 0, 0), max(1, t // 2), cv2.LINE_AA)

    r = max(22, w // 14)
    c = (w - r - 16, r + 16)
    ok = len(found) == 0
    lamp = (40, 200, 90) if ok else (230, 50, 50)
    cv2.circle(img, c, r + 4, (255, 255, 255), -1)
    cv2.circle(img, c, r, lamp, -1)
    status = "OK" if ok else "NG"
    s_txt = r / 28.0
    (tw, th), _ = cv2.getTextSize(status, F, s_txt, 3)
    cv2.putText(img, status, (c[0] - tw // 2, c[1] + th // 2), F, s_txt, (255, 255, 255), 3, cv2.LINE_AA)
    return img
