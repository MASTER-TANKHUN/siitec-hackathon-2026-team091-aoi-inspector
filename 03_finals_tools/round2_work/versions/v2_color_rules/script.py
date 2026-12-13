import time
import numpy as np
import cv2

# ทีม 091 อะไรนะ · รอบชิง: AI (OWLv2) หาตัวบอร์ด → OpenCV ดูว่าเป็นบอร์ดแบบไหน และชิ้นส่วนไหนหาย
# ทุกเกณฑ์วัดเป็น "สัดส่วนของบอร์ด" จึงไม่ขึ้นกับว่าบอร์ดอยู่ใกล้หรือไกลกล้อง หรือหมุนไปทางไหน

BOARD_MIN = 0.15   # คะแนน OWLv2 ขั้นต่ำของกรอบบอร์ด (ต่ำกว่านี้ใช้สีฟ้าหาบอร์ดเองทั้งภาพ)
L = 400            # ย่อ/ขยายบอร์ดให้ด้านยาว 400 px ก่อนวัด

T = {                       # เกณฑ์ (ตั้งจากรูปฝึก + VisA ชุด train 75%)
    "fc75_aspect": 1.65,    # ด้านยาว/ด้านสั้น น้อยกว่านี้ = FC-75 (เกือบสี่เหลี่ยมจัตุรัส)
    "front_fill": 0.45,     # สัดส่วนสีฟ้าบนบอร์ด น้อยกว่านี้ = HC-SR04 ด้านหน้า (วงกลมใหญ่ 2 วงบังพื้นฟ้า)
    "grille_hf": 9.0,       # ลายตะแกรงละเอียดในวงกลม มากกว่านี้ = มีตะแกรง
    "ir_end": 0.30,         # ของยื่นออกปลายด้านสั้น มากกว่านี้ = โมดูล IR (หลอด LED + ขา pin)
    "pot_lblue": 0.07,      # โมดูล IR: สัดส่วน trimpot สีฟ้าอ่อน น้อยกว่านี้ = trimpot หาย
    "led_dark": 0.05,       # โมดูล IR: หลอดสีดำที่ปลายบอร์ด น้อยกว่านี้ = หลอด IR หาย
    "ic_zone": 0.15,        # ด้านหลัง HC-SR04: ความเข้มของชิปในโซนซ้าย/กลาง/ขวา โซนไหนน้อยกว่านี้ = ชิปหาย
    "usb_end": 0.07,        # FC-75: ช่อง USB ยื่นออกปลายบอร์ด น้อยกว่านี้ = USB หาย
}
VOTE = 5           # โหมดต่อเนื่อง: ตัดสินจากผลล่าสุดกี่ภาพ (กันไฟกะพริบ)

COLOR = {"ok": "RGB 0 255 0", "grille": "RGB 255 0 0", "ic": "RGB 0 0 255", "ir": "RGB 255 255 0", "usb": "RGB 255 0 255"}
THAI = {"ok": "OK ครบ", "grille": "NG ตะแกรงหาย", "ic": "NG ชิปหาย", "ir": "NG trimpot/หลอด IR หาย", "usb": "NG USB หาย"}
NAME = {"front": "HC-SR04 หน้า", "back": "HC-SR04 หลัง", "irmod": "โมดูล IR", "fc75": "FC-75"}


def blue_mask(hsv):
    m = cv2.inRange(hsv, (85, 35, 40), (125, 255, 255))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def photo_region(hsv):
    """การ์ดกระดาษ: ขอบขาวล้อมรูป -> mask ของรูปข้างใน (ช่องโหว่ที่ใหญ่ที่สุดในส่วนสีขาว) หรือ None"""
    white = ((hsv[..., 1] < 45) & (hsv[..., 2] > 150)).astype(np.uint8)
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, hier = cv2.findContours(white, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return None
    holes = [c for c, h in zip(cnts, hier[0]) if h[3] >= 0]          # ขอบด้านในของสีขาว = รูป
    if not holes:
        return None
    c = max(holes, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.02 * white.size:
        return None
    m = np.zeros(white.shape, np.uint8)
    cv2.fillPoly(m, [cv2.convexHull(c)], 1)
    return cv2.dilate(m, np.ones((9, 9), np.uint8))


def find_board(image, box=None):
    """สีฟ้าก้อนใหญ่ที่สุด (ในรูปบนการ์ด / ในกรอบของ AI ถ้ามี) -> (hull, minAreaRect) หรือ None"""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    m = blue_mask(hsv)
    photo = photo_region(hsv)
    if photo is not None and (m * photo).sum() > 0.002 * m.size * 255:
        m = m * photo
    if box is not None:
        h, w = m.shape
        x1, y1, x2, y2 = box
        px, py = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
        keep = np.zeros_like(m)
        keep[int(max(0, y1 - py)):int(min(h, y2 + py)), int(max(0, x1 - px)):int(min(w, x2 + px))] = 1
        m = m * keep
    k = max(5, int(0.02 * max(m.shape)))                        # ชิ้นฟ้าที่ถูกชิ้นส่วนสีอื่นตัดขาด ให้รวมเป็นบอร์ดเดียว
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((k, k), np.uint8)))
    if n < 2:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    pts = cv2.findNonZero(((lab == i) & (m > 0)).astype(np.uint8))
    if pts is None or len(pts) < 0.002 * m.size:
        return None
    hull = cv2.convexHull(pts)
    return hull, cv2.minAreaRect(hull)


def upright(image, rect, pad=0.0):
    """หมุนให้ด้านยาวของบอร์ดเป็นแนวนอน ตัดเฉพาะบอร์ด (+ขอบ pad เท่าของด้านยาว) ย่อให้บอร์ดยาว L"""
    (cx, cy), (w, h), ang = rect
    if w < h:
        w, h, ang = h, w, ang + 90
    s = L / w
    M = cv2.getRotationMatrix2D((cx, cy), ang, s)
    M[0, 2] += L / 2 + pad * L - cx
    M[1, 2] += h * s / 2 + pad * L - cy
    size = (int(L * (1 + 2 * pad)), int(h * s + 2 * pad * L))
    return cv2.warpAffine(image, M, size, flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE), h * s


def disc_texture(crop):
    """HC-SR04 หน้า: หาวงกลมฝั่งละวง แล้ววัดลายละเอียดในวง (ตะแกรง = ลายถี่, ไม่มีตะแกรง = เรียบ)"""
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    gb = cv2.GaussianBlur(g, (5, 5), 1.5)
    gf = g.astype(np.float32)
    hf = np.abs(gf - cv2.GaussianBlur(gf, (0, 0), 2.0))
    out = []
    for side in (0, 1):
        half = gb[:, side * L // 2:(side + 1) * L // 2]
        c = cv2.HoughCircles(half, cv2.HOUGH_GRADIENT, dp=1.2, minDist=L, param1=80, param2=20,
                             minRadius=int(0.13 * L), maxRadius=int(0.22 * L))
        if c is None:
            out.append(0.0)
            continue
        x, y, r = c[0][0]
        mm = np.zeros(g.shape, np.uint8)
        cv2.circle(mm, (int(x + side * L // 2), int(y)), int(r * 0.55), 1, -1)
        out.append(float(hf[mm > 0].mean()))
    return out


def measure(image, box=None):
    """วัดค่าทุกอย่างของบอร์ดในภาพ -> dict (หรือ None ถ้าไม่เจอบอร์ด)"""
    b = find_board(image, box)
    if b is None:
        return None
    hull, rect = b
    (_, _), (w, h), _ = rect
    f = {"aspect": max(w, h) / max(1.0, min(w, h)), "rect": rect}
    crop, hh = upright(image, rect)
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    H, S, V = [hsv[..., i].astype(np.int32) for i in range(3)]
    bm = blue_mask(hsv) > 0
    A = crop.shape[0] * crop.shape[1]
    vb = float(np.median(V[bm])) if bm.any() else 128.0          # ความสว่างของพื้นบอร์ด
    f["fill"] = float(bm.sum() / A)                                 # สัดส่วนที่เป็นสีฟ้า (หน้า HC-SR04 มีวงกลมใหญ่ 2 วง จึงน้อย)
    dark = ((V < 0.55 * vb) & (S < 120)).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(dark)
    blobs = sorted((st[1:, cv2.CC_STAT_AREA] / A).tolist(), reverse=True) if n > 1 else []
    f["dark"] = float(dark.sum() / A)
    f["chips"] = float(sum(x for x in blobs if x > 0.008))            # ก้อนดำขนาดชิปขึ้นไป
    # ด้านหลัง HC-SR04: ชิป 3 ตัว อยู่ซ้าย กลาง ขวา (หมุนกลับหัวก็ยังซ้าย-กลาง-ขวา) ชิป = สีเทาเข้ม ไม่ฟ้า ไม่ขาว
    sb = float(np.median(S[bm])) if bm.any() else 150.0
    chip = ((S < 0.5 * sb) & (V < 0.85 * vb)).astype(np.float32)
    col = chip[int(0.2 * chip.shape[0]):int(0.85 * chip.shape[0])].mean(0)
    win = max(3, int(0.06 * L))
    col = np.convolve(col, np.ones(win) / win, mode="same")
    f["ic_zones"] = [float(col[int(a * L):int(b * L)].max()) for a, b in ((0.0, 0.25), (0.38, 0.62), (0.75, 1.0))]
    f["lblue"] = float(((H >= 85) & (H <= 125) & (S > 30) & (S < 150) & (V > max(170, vb + 30))).sum() / A)
    f["disc"] = disc_texture(crop)
    # ของที่ยื่นออกนอกบอร์ดทางด้านสั้น (หลอด LED/ขา pin ของโมดูล IR, ช่อง USB ของ FC-75)
    ext, _ = upright(image, rect, pad=0.25)
    E = ext.astype(np.float32)
    P = int(0.25 * L)
    top, bot = P, int(P + hh)
    band = np.concatenate([E[:max(1, top - 5), P:-P].reshape(-1, 3), E[bot + 5:, P:-P].reshape(-1, 3)])
    bg = np.median(band, 0)                                          # สีพื้นหลังรอบบอร์ด
    ends = [E[top:bot, :P - 3], E[top:bot, -P + 3:]]
    diff = [float((np.linalg.norm(x - bg, axis=2) > 45).mean()) for x in ends]
    i = int(np.argmax(diff))
    f["end_obj"], f["end_min"] = max(diff), min(diff)
    eh = cv2.cvtColor(ends[i].astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.int32)
    bgv = float(cv2.cvtColor(bg.reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV)[0, 0, 2])
    f["end_dark"] = float(((eh[..., 2] < min(0.5 * vb, bgv - 25)) & (eh[..., 1] < 140)).mean())   # หลอด IR สีดำ
    return f


def decide(f):
    """ค่าที่วัด -> (แบบบอร์ด, ผล ok/grille/ic/ir/usb, เหตุผล)"""
    if f["aspect"] < T["fc75_aspect"]:
        ok = f["end_obj"] >= T["usb_end"]
        return "fc75", "ok" if ok else "usb", f"usb_end {f['end_obj']:.3f}"
    if f["fill"] < T["front_fill"]:
        ok = min(f["disc"]) >= T["grille_hf"]
        return "front", "ok" if ok else "grille", f"disc {f['disc'][0]:.1f} {f['disc'][1]:.1f}"
    if f["end_obj"] >= T["ir_end"]:
        ok = f["lblue"] >= T["pot_lblue"] and f["end_dark"] >= T["led_dark"]
        return "irmod", "ok" if ok else "ir", f"lblue {f['lblue']:.3f} led {f['end_dark']:.3f}"
    ok = min(f["ic_zones"]) >= T["ic_zone"]
    return "back", "ok" if ok else "ic", "ic " + " ".join(f"{x:.2f}" for x in f["ic_zones"])


def my_preprocess(image):
    return image


history = []       # ผลของภาพล่าสุด (โหมดต่อเนื่อง)


def my_filter(image, detections):
    global history
    boards = [d for d in detections if d["label"] == "board" and d["score"] >= BOARD_MIN]
    best = max(boards, key=lambda d: d["score"]) if boards else None
    f = measure(image, best["box"] if best else None)
    if f is None:
        history = []
        return []
    kind, res, why = decide(f)
    if best is None:
        pts = cv2.boxPoints(f["rect"])
        best = {"label": "board", "score": 0.0, "box": [float(pts[:, 0].min()), float(pts[:, 1].min()),
                                                        float(pts[:, 0].max()), float(pts[:, 1].max())]}
    now = time.time()
    history = [h for h in history if now - h[0] < 2.0 and h[1] == kind][-(VOTE - 1):] + [(now, kind, res)]
    votes = [h[2] for h in history]
    final = max(set(votes), key=votes.count)
    d = dict(best, type=kind, result=final, why=why)
    print(NAME[kind], THAI[final], "|", why)
    return [d]


def my_control(found, sensors):
    if not found:
        return ["LED R 0", "RGB 0 0 0"]          # ไม่เจอบอร์ด: ไฟดับ
    res = found[0]["result"]
    return ["LED R 0" if res == "ok" else "LED R 1", COLOR[res]]


def my_draw(image, found, answers):
    img = image.copy()
    t = max(2, img.shape[0] // 300)
    for d in found:
        x1, y1, x2, y2 = map(int, d["box"])
        color = (0, 200, 0) if d.get("result") == "ok" else (255, 40, 40)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, t)
        text = f'{d.get("type", "")} {d.get("result", "")}'.upper()
        cv2.putText(img, text, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, t / 3, color, max(1, t // 2), cv2.LINE_AA)
    return img
