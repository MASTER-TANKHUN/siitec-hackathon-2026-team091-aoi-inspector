"""cvlib: ฟังก์ชัน OpenCV ที่ใช้ซ้ำได้ ดึงมาจากตัวส่งรอบ 1 (01_submission/submit_v9/script.py)

ใช้ได้กับโจทย์ใหม่ที่เป็นชิ้นงานอื่น import แค่ math / numpy / cv2 จึงคัดลอกทั้งไฟล์ไปวางใน my_filter ได้
(กติการอบ 1: โค้ดที่ส่ง import ได้แค่ math, numpy, cv2)

หลักการ: OpenCV หา "หลักฐาน" (แผนที่ความผิดปกติ) แล้วใช้เลือกกรอบเดิมของ OWLv2 ไม่สร้างกรอบเอง
ภาพทุกภาพเป็น numpy RGB uint8 ตามที่ my_filter ได้รับ  กรอบเป็น [x1, y1, x2, y2] พิกัดภาพเต็ม
ทุกฟังก์ชันไม่ขึ้นกับทิศของภาพ (ยกเว้นที่เขียนไว้)  คณิตศาสตร์ของแต่ละอันอธิบายใน MATH_BEHIND.md

ฟังก์ชันที่มี (ใช้กับอะไร):
  กรอบ        iou, contain_frac, box_area_frac, box_to_grid, nms_same_label, keep_original
  ชิ้นงาน      resize_small, part_mask, fill_largest, part_center
  แผนที่ผิดปกติ rotational_asymmetry (ชิ้นงานสมมาตรเมื่อหมุน เช่น น็อต เฟือง)
              polar_unwrap / polar_back / angular_anomaly (ชิ้นงานกลม เช่น ปากขวด ฝา แหวน)
              tangential_energy (รอยบิ่นตัดขวางขอบกลม: e_tan)
              frangi_dark_valley + skeleton_longest (รอยร้าว ร่องเส้นยาว)
              chroma_deviation (สีเพี้ยนจากเนื้อปกติ ใน Lab)
              local_contrast (จุดต่างจากผิวรอบข้าง)
              white_mask / dark_blobs_fullres (หมึกขาว, รูมืดที่ความละเอียดเต็ม)
  ตัดสิน       anomaly_score, normal_gate, hot_roi, component_rois, angular_hot_bins,
              score_box_on_map, select_box_by_evidence
"""
import math
import numpy as np
import cv2


# ------------------------------------------------------------------ กรอบ

def iou(a, b):
    """|A∩B| / |A∪B| ของกรอบ [x1,y1,x2,y2]"""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def contain_frac(small_b, big_b):
    """กรอบเล็กอยู่ในกรอบใหญ่กี่ส่วน (หารด้วยพื้นที่กรอบเล็ก)"""
    w = min(small_b[2], big_b[2]) - max(small_b[0], big_b[0])
    h = min(small_b[3], big_b[3]) - max(small_b[1], big_b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return (w * h) / max((small_b[2] - small_b[0]) * (small_b[3] - small_b[1]), 1e-6)


def box_area_frac(box, w_img, h_img):
    """พื้นที่กรอบเป็นสัดส่วนของพื้นที่ภาพ (ใช้กับ SIZE_BOUNDS)"""
    return ((box[2] - box[0]) * (box[3] - box[1])) / max(w_img * h_img, 1)


def box_to_grid(box, w_img, h_img, gh, gw):
    """แปลงกรอบภาพเต็มเป็นช่วง index บนแผนที่ขนาด gh×gw (เช่น แผนที่ 256 px) คืน (y1, y2, x1, x2)"""
    x1 = max(0, min(gw - 1, int(box[0] / w_img * gw)))
    y1 = max(0, min(gh - 1, int(box[1] / h_img * gh)))
    x2 = max(x1 + 1, min(gw, int(math.ceil(box[2] / w_img * gw))))
    y2 = max(y1 + 1, min(gh, int(math.ceil(box[3] / h_img * gh))))
    return y1, y2, x1, x2


def grid_to_box(x, y, bw, bh, gw, gh, w_img, h_img, pad=0):
    """แปลงกรอบบนแผนที่ gw×gh กลับเป็นพิกัดภาพเต็ม (ใช้ทำ ROI อ้างอิง ไม่ใช่กรอบส่งออก)"""
    return [max(0.0, (x - pad) / gw * w_img), max(0.0, (y - pad) / gh * h_img),
            min(float(w_img), (x + bw + pad) / gw * w_img), min(float(h_img), (y + bh + pad) / gh * h_img)]


def nms_same_label(dets, overlap=0.5, max_per_class=None, default_max=2, max_boxes=10):
    """ตัดกรอบซ้ำในป้ายเดียวกัน (เรียงคะแนนมากไปน้อยก่อน) และจำกัดจำนวนต่อป้าย"""
    max_per_class = max_per_class or {}
    final, counts = [], {}
    for d in sorted(dets, key=lambda d: -d["score"]):
        c = d["label"]
        if any(k["label"] == c and iou(d["box"], k["box"]) > overlap for k in final):
            continue
        if counts.get(c, 0) >= max_per_class.get(c, default_max):
            continue
        counts[c] = counts.get(c, 0) + 1
        final.append(d)
    return final[:max_boxes]


def keep_original(selected, detections):
    """คืนเฉพาะ detection เดิมของ OWLv2 (ป้าย กรอบ คะแนนไม่แก้) ที่ตรงกับ selected  ใช้เป็นบรรทัดสุดท้ายของ my_filter
    กันพลาดกรณีโค้ดเผลอแก้คะแนนหรือกรอบระหว่างทาง (กติการอบ 1 ข้อ 1)"""
    out, used = [], set()
    for d in selected:
        same = [(i, o) for i, o in enumerate(detections)
                if i not in used and o["label"] == d["label"] and list(o["box"]) == list(d["box"])]
        if same:
            i, o = max(same, key=lambda p: p[1]["score"])
            used.add(i)
            out.append({"label": o["label"], "score": o["score"], "box": list(o["box"])})
    out.sort(key=lambda x: x["score"], reverse=True)
    return out


# ------------------------------------------------------------------ ชิ้นงาน

def resize_small(image, size=256):
    """ย่อภาพเป็น size×size (INTER_AREA) งานส่วนใหญ่ทำที่ 256 px เพื่อความเร็ว ระวังตำหนิจิ๋วหาย"""
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def part_mask(small, bright_bg):
    """แยกชิ้นงานจากพื้นหลังด้วย Otsu แล้วเก็บก้อนใหญ่สุด  bright_bg=True เมื่อพื้นหลังสว่างกว่าชิ้นงาน  คืน uint8 0/1"""
    g = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (0, 0), 3)
    flag = cv2.THRESH_BINARY_INV if bright_bg else cv2.THRESH_BINARY
    _, m = cv2.threshold(g, 0, 255, flag + cv2.THRESH_OTSU)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return (m > 0).astype(np.uint8)
    return (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)


def fill_largest(mask):
    """เติมรูในก้อนใหญ่สุด (เช่น รูกลางน็อต) คืน uint8 0/1"""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return mask.astype(np.uint8)
    out = np.zeros_like(mask, dtype=np.uint8)
    cv2.drawContours(out, [max(cnts, key=cv2.contourArea)], -1, 1, thickness=cv2.FILLED)
    return out


def part_center(mask, prefer_hole=True):
    """จุดศูนย์กลางชิ้นงาน: ถ้ามีรูกลางที่ไม่แตะขอบภาพ (น็อต แหวน) ใช้จุดกลางรูซึ่งแม่นกว่า ไม่งั้นใช้ median ของ mask
    คืน (cx, cy, radius_equiv) หน่วยพิกเซลของ mask"""
    h, w = mask.shape[:2]
    if prefer_hole:
        nh, _, st, cen = cv2.connectedComponentsWithStats((1 - mask).astype(np.uint8))
        best, c = 0, None
        for k in range(1, nh):
            x, y, bw, bh, area = st[k]
            if x > 0 and y > 0 and x + bw < w and y + bh < h and area > best:
                best, c = area, (float(cen[k][0]), float(cen[k][1]))
        if c is not None:
            return c[0], c[1], float(math.sqrt(mask.sum() / math.pi))
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return w / 2.0, h / 2.0, min(w, h) * 0.4
    return float(np.median(xs)), float(np.median(ys)), float(math.sqrt(mask.sum() / math.pi))


# ------------------------------------------------------------------ แผนที่ความผิดปกติ

def rotational_asymmetry(small, mask, center, angles=(90, 180, 270), jitter=(-3.0, -1.5, 0.0, 1.5, 3.0),
                         blur=1.8, chroma_w=2.5):
    """ชิ้นงานที่สมมาตรเมื่อหมุน (น็อตหกเหลี่ยม: 90/180/270 · เฟือง n ฟัน: 360/n): หมุนแล้วลบกับตัวเอง
    ส่วนที่ไม่ตรงกันในทุกมุม = ตำหนิ (ใช้ min ข้ามมุม เพื่อไม่ให้ลายปกติที่ต่างกันบางมุมถูกนับ)
    ลองมุมเผื่อ jitter เพราะจุดศูนย์กลางคลาดได้  dilate/erode 5×5 ทำให้ทนการเลื่อน 2 px
    คืน {"color": แผนที่ต่างของสี Lab, "shape": แผนที่ต่างของรูปร่าง mask (ขางอ/ชิ้นส่วนหาย)} ขนาดเท่า small"""
    size_h, size_w = small.shape[:2]
    cx, cy = center[0], center[1]
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (0, 0), blur), cv2.COLOR_RGB2LAB).astype(np.float32)
    feat = np.stack([lab[:, :, 0], lab[:, :, 1] * chroma_w, lab[:, :, 2] * chroma_w], axis=2)
    k5 = np.ones((5, 5), np.uint8)
    m = mask.astype(np.uint8)
    mf = m.astype(np.float32)
    cols, shps = [], []
    for ang in angles:
        best_c, best_cm, best_s, best_sm = None, 1e18, None, 1e18
        for da in jitter:
            R = cv2.getRotationMatrix2D((cx, cy), ang + da, 1.0)
            rot = cv2.warpAffine(feat, R, (size_w, size_h), borderMode=cv2.BORDER_REPLICATE)
            d_ch = np.maximum(feat - cv2.dilate(rot, k5), 0.0) + np.maximum(cv2.erode(rot, k5) - feat, 0.0)
            d = np.sqrt((d_ch ** 2).sum(axis=2))
            if d.mean() < best_cm:
                best_cm, best_c = float(d.mean()), d
            ru = (cv2.warpAffine(mf, R, (size_w, size_h), borderValue=0) > 0.5).astype(np.uint8)
            sd = (np.maximum(m.astype(np.int16) - cv2.dilate(ru, k5).astype(np.int16), 0)
                  + np.maximum(ru.astype(np.int16) - cv2.dilate(m, k5).astype(np.int16), 0)).astype(np.float32)
            if sd.sum() < best_sm:
                best_sm, best_s = float(sd.sum()), sd
        cols.append(best_c)
        shps.append(best_s)
    return {"color": np.min(cols, axis=0),
            "shape": cv2.GaussianBlur(np.min(shps, axis=0) * 100.0, (0, 0), 2.0)}


def polar_unwrap(img, center, radius, n_ang=360, n_rad=None):
    """คลี่วงกลมเป็นแถบ: แถว = มุม (n_ang ช่อง), คอลัมน์ = รัศมี 0..radius  (warpPolar)"""
    n_rad = n_rad or max(16, int(radius))
    return cv2.warpPolar(img, (n_rad, n_ang), (center[0], center[1]), radius, cv2.WARP_POLAR_LINEAR)


def polar_back(pol, center, radius, out_hw):
    """แปลงแถบเชิงขั้วกลับเป็นภาพปกติขนาด out_hw=(h, w)"""
    h, w = out_hw
    out = cv2.warpPolar(pol.astype(np.float32), (w, h), (center[0], center[1]), radius,
                        cv2.WARP_POLAR_LINEAR + cv2.WARP_INVERSE_MAP)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def angular_anomaly(small, center, radius, blur=1.5, chroma_w=1.5, tol=5, n_ang=360):
    """ชิ้นงานกลม: ที่รัศมีเดียวกัน ทุกมุมควรเหมือนกัน → median ตามแนวมุมคือ "ภาพปกติ"
    ส่วนที่ต่างจากช่วง [erode, dilate] ของ median (กว้าง tol ช่อง) = ตำหนิ  ไม่ขึ้นกับการหมุนภาพ
    คืน (แผนที่ภาพปกติขนาดเท่า small, แผนที่เชิงขั้ว n_ang×n_rad)"""
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (0, 0), blur), cv2.COLOR_RGB2LAB).astype(np.float32)
    pol = polar_unwrap(lab, center, radius, n_ang)
    med = np.median(pol, axis=0, keepdims=True)
    hi = cv2.dilate(med, np.ones((1, tol), np.uint8))
    lo = cv2.erode(med, np.ones((1, tol), np.uint8))
    ex = np.maximum(pol - hi, 0.0) + np.maximum(lo - pol, 0.0)
    d_pol = np.sqrt(ex[:, :, 0] ** 2 + chroma_w * ex[:, :, 1] ** 2 + chroma_w * ex[:, :, 2] ** 2)
    return polar_back(d_pol, center, radius, small.shape[:2]), d_pol


def tangential_energy(gray, center, radius, r_lo=0.35, r_hi=0.96, k=1.0, blur_sigma=0.8):
    """e_tan = max(0, |g_t| − k·|g_r|) บนวงแหวน r_lo..r_hi ของรัศมี
    ขอบกลมปกติมีเกรเดียนต์ตามแนวรัศมี (g_r) รอยบิ่น/ร้าวที่ตัดขวางวงทำให้ g_t สูง (v9: AUROC 0.9981 บนขวด 5 ทิศ)
    ใช้ภาพความละเอียดเต็มสำหรับตำหนิจิ๋ว  gray = float32  คืน {"e", "g_tan", "g_rad", "ring"}"""
    h, w = gray.shape[:2]
    g = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), blur_sigma) if blur_sigma <= 1.0 else \
        cv2.GaussianBlur(gray.astype(np.float32), (0, 0), blur_sigma)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    dx, dy = xx - center[0], yy - center[1]
    rr = np.sqrt(dx * dx + dy * dy)
    inv = 1.0 / np.maximum(rr, 1.0)
    ct, st = dx * inv, dy * inv
    ring = ((rr >= r_lo * radius) & (rr <= r_hi * radius)).astype(np.float32)
    g_tan = np.abs(-gx * st + gy * ct) * ring
    g_rad = np.abs(gx * ct + gy * st) * ring
    return {"e": np.maximum(0.0, g_tan - k * g_rad), "g_tan": g_tan, "g_rad": g_rad, "ring": ring}


def frangi_dark_valley(gray, mask, sigmas=(1.5, 3.0, 5.0)):
    """Hessian/Frangi หาร่องมืดเส้นยาว (รอยร้าว): โค้งมากทิศเดียว ต่างจากรูที่โค้งสองทิศ  ไม่ขึ้นกับการหมุน
    gray = float32, mask = 0/1  ค่าตอบสนอง > ~10 ถือว่าเป็นร่อง (ค่าจาก v9 บนเฮเซลนัท 256 px)"""
    best = np.zeros_like(gray, dtype=np.float32)
    for sig in sigmas:
        g = cv2.GaussianBlur(gray, (0, 0), sig)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) * 0.25
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) * 0.25
        dxx = cv2.Sobel(gx, cv2.CV_32F, 1, 0, ksize=3) * 0.25 * (sig * sig)
        dyy = cv2.Sobel(gy, cv2.CV_32F, 0, 1, ksize=3) * 0.25 * (sig * sig)
        dxy = cv2.Sobel(gx, cv2.CV_32F, 0, 1, ksize=3) * 0.25 * (sig * sig)
        tr = dxx + dyy
        diff = np.sqrt((dxx - dyy) ** 2 + 4.0 * dxy * dxy)
        l1, l2 = 0.5 * (tr - diff), 0.5 * (tr + diff)
        swap = np.abs(l1) > np.abs(l2)
        la, lb = np.where(swap, l2, l1), np.where(swap, l1, l2)
        rb2 = (la / (lb + 1e-6)) ** 2
        s2 = la * la + lb * lb
        resp = np.where(lb > 0, np.exp(-rb2 / 0.5) * (1.0 - np.exp(-s2 / 288.0)) * lb, 0.0)
        best = np.maximum(best, resp.astype(np.float32))
    return best * mask.astype(np.float32)


def skeleton_longest(bw, max_iter=35):
    """ความยาว (จำนวนพิกเซล) ของเส้นโครงกระดูกก้อนที่ยาวที่สุด ใช้วัดความยาวรอยร้าว (ไม่ใช้ cv2.ximgproc)"""
    img = (bw > 0).astype(np.uint8) * 255
    skel = np.zeros_like(img)
    elem = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    for _ in range(max_iter):
        er = cv2.erode(img, elem)
        skel = cv2.bitwise_or(skel, cv2.subtract(img, cv2.dilate(er, elem)))
        img = er
        if cv2.countNonZero(img) == 0:
            break
    n, _, st, _ = cv2.connectedComponentsWithStats((skel > 0).astype(np.uint8))
    return max((int(st[k, cv2.CC_STAT_AREA]) for k in range(1, n)), default=0)


def chroma_deviation(image, mask, blur=1.0, erode_px=5):
    """สีเพี้ยนจากเนื้อปกติ: √((a−ã)² + (b−b̃)²) ใน Lab โดย ã, b̃ = median ทั้งชิ้น (ไม่ไวต่อเงา เพราะไม่ใช้ L)
    คืน {"dch": แผนที่สีเพี้ยน, "dL": ความสว่างเทียบ median, "mask": mask ที่หดแล้ว}  ใช้ได้ทั้งภาพย่อและภาพเต็ม"""
    m = mask.astype(np.uint8)
    if m.shape[:2] != image.shape[:2]:
        m = cv2.resize(m, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    if erode_px > 1:
        m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px, erode_px)))
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (0, 0), blur), cv2.COLOR_RGB2LAB).astype(np.float32)
    if m.sum() < 50:
        z = np.zeros(image.shape[:2], np.float32)
        return {"dch": z, "dL": z, "mask": m}
    mL, ma, mb = [float(np.median(lab[:, :, k][m > 0])) for k in range(3)]
    dch = np.sqrt((lab[:, :, 1] - ma) ** 2 + (lab[:, :, 2] - mb) ** 2) * m
    return {"dch": dch, "dL": (lab[:, :, 0] - mL) * m, "mask": m}


def local_contrast(small, mask, sigma=14.0, blur=1.2):
    """ความต่าง Lab ของแต่ละจุดเทียบกับผิวรอบข้าง (ค่าเฉลี่ยถ่วง Gaussian เฉพาะในชิ้นงาน)
    ใช้กับผิวที่ไม่สม่ำเสมอทั้งชิ้น (เฮเซลนัท ไม้ ผลไม้) ที่เทียบกับ median ทั้งชิ้นไม่ได้"""
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (0, 0), blur), cv2.COLOR_RGB2LAB).astype(np.float32)
    mf = mask.astype(np.float32)
    den = cv2.GaussianBlur(mf, (0, 0), sigma) + 1e-6
    bg = np.stack([cv2.GaussianBlur(lab[:, :, c] * mf, (0, 0), sigma) / den for c in range(3)], axis=2)
    return np.sqrt(((lab - bg) ** 2).sum(axis=2)) * mf


def white_mask(image, v_min=180, s_max=65):
    """พิกเซลสีขาว (V สูง S ต่ำ ใน HSV) เช่น หมึกพิมพ์ขาว ฉลาก"""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    return (hsv[:, :, 2] > v_min) & (hsv[:, :, 1] < s_max)


def dark_blobs_fullres(gray_full, mask, dark_max=48.0, drop_min=28.0, min_area=25, bg_sigma=25.0):
    """หาจุดมืดที่ความละเอียดเต็ม (รู หลุม) ที่มืดกว่าพื้นรอบข้างอย่างน้อย drop_min
    คืน list ของ (area, aspect, fill, peak_drop, roi) เรียงพื้นที่มากไปน้อย  aspect ≈1 และ fill สูง = รูกลม"""
    h, w = gray_full.shape[:2]
    m = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    k = max(15, int(min(h, w) * 0.04))
    m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    drop = (cv2.GaussianBlur(gray_full, (0, 0), bg_sigma) - gray_full) * m
    bw = ((gray_full < dark_max) & (drop > drop_min) & (m > 0)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw)
    out = []
    for i in range(1, n):
        x, y, bw_k, bh_k, ar = st[i]
        if ar < min_area:
            continue
        pad = max(14, int(0.45 * max(bw_k, bh_k)))
        out.append((int(ar), max(bw_k, bh_k) / max(min(bw_k, bh_k), 1), ar / max(bw_k * bh_k, 1),
                    float(drop[lab == i].max()),
                    [max(0.0, float(x - pad)), max(0.0, float(y - pad)),
                     min(float(w), float(x + bw_k + pad)), min(float(h), float(y + bh_k + pad))]))
    out.sort(key=lambda z: z[0], reverse=True)
    return out


# ------------------------------------------------------------------ ตัดสิน

def anomaly_score(amap, q=99.8):
    """คะแนนความผิดปกติทั้งภาพ = percentile 99.8 (ทน noise จุดเดียวกว่า max)"""
    return float(np.percentile(amap, q))


def normal_gate(amap, threshold, q=99.8):
    """True = ภาพดูปกติ ควรคืนกรอบว่าง  เลือก threshold ให้ต่ำกว่าภาพมีตำหนิที่ต่ำสุดในชุด tune พอสมควร (เผื่อระยะ)"""
    return anomaly_score(amap, q) < threshold


def hot_roi(amap, thr, w_img, h_img, min_px=20, pad=5):
    """กรอบล้อมพิกเซลที่ amap ≥ thr ทั้งหมด (พิกัดภาพเต็ม) ใช้เป็น ROI อ้างอิงเลือกกรอบ OWLv2  ไม่พอ min_px → None"""
    ys, xs = np.nonzero(amap >= thr)
    if xs.size < min_px:
        return None
    gh, gw = amap.shape[:2]
    return grid_to_box(xs.min(), ys.min(), xs.max() - xs.min(), ys.max() - ys.min(), gw, gh, w_img, h_img, pad)


def component_rois(amap, thr, w_img, h_img, min_area=12, pad=7):
    """แยกก้อนพิกเซล amap ≥ thr แต่ละก้อนเป็น ROI คืน list ของ (area*peak, area, peak, roi) เรียงมากไปน้อย"""
    bw = (amap >= thr).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw)
    gh, gw = amap.shape[:2]
    out = []
    for k in range(1, n):
        x, y, bw_k, bh_k, ar = st[k]
        if ar < min_area:
            continue
        pk = float(amap[lab == k].max())
        out.append((ar * pk, int(ar), pk, grid_to_box(x, y, bw_k, bh_k, gw, gh, w_img, h_img, pad)))
    out.sort(key=lambda z: z[0], reverse=True)
    return out


def angular_hot_bins(hot, center, n_bins=36, min_px=3):
    """นับว่าพิกเซลผิดปกติ (hot = 0/1) กระจายอยู่กี่ช่องมุม (ช่องละ 360/n_bins องศา)
    ตำหนิจริงมักกระจุกไม่กี่ช่อง แสงสะท้อนรอบวงมักกระจายหลายช่อง/อยู่ตรงข้ามกัน  คืน (จำนวนช่อง, จำนวนคู่ตรงข้าม)"""
    h, w = hot.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    ang = (np.degrees(np.arctan2(yy - center[1], xx - center[0])) % 360.0)[hot > 0]
    bins = np.bincount((ang // (360.0 / n_bins)).astype(int) % n_bins, minlength=n_bins)
    flag = bins >= min_px
    half = n_bins // 2
    return int(flag.sum()), int(sum(1 for i in range(half) if flag[i] and flag[i + half]))


def score_box_on_map(box, amap, w_img, h_img, q=95):
    """ค่าหลักฐานในกรอบ: percentile q ของ amap ภายในกรอบ (amap ย่อหรือเต็มก็ได้)"""
    gh, gw = amap.shape[:2]
    y1, y2, x1, x2 = box_to_grid(box, w_img, h_img, gh, gw)
    sub = amap[y1:y2, x1:x2]
    return float(np.percentile(sub, q)) if sub.size else 0.0


def select_box_by_evidence(detections, label, ref_roi, hot=None, w_img=1, h_img=1, min_iou=0.28, min_score=0.0,
                           dens_w=0.0):
    """เลือกกรอบ OWLv2 เดิม (ป้าย label) ที่ตรงกับบริเวณผิดปกติที่สุด  ไม่สร้างกรอบใหม่
    rank = 0.75·IoU(กรอบ, ref_roi) + 0.25·(สัดส่วนพิกเซล hot ที่อยู่ในกรอบ)  (ผสมความหนาแน่นด้วย dens_w)
    hot = แผนที่ 0/1 ของพิกเซลผิดปกติ (ไม่ใส่ก็ได้ → ใช้ IoU อย่างเดียว)  คืนกรอบ หรือ None"""
    best_rank, best_box = 0.0, None
    tot = float(hot.sum()) if hot is not None else 0.0
    for d in detections:
        if d["label"] != label or d["score"] < min_score or ref_roi is None:
            continue
        iv = iou(d["box"], ref_roi)
        if iv < min_iou:
            continue
        if hot is not None and tot > 1.0:
            gh, gw = hot.shape[:2]
            y1, y2, x1, x2 = box_to_grid(d["box"], w_img, h_img, gh, gw)
            sub = hot[y1:y2, x1:x2]
            rank = (1.0 - dens_w) * (0.75 * iv + 0.25 * float(sub.sum()) / tot) + dens_w * float(sub.mean())
        else:
            rank = iv
        if rank > best_rank:
            best_rank, best_box = rank, list(d["box"])
    return best_box
