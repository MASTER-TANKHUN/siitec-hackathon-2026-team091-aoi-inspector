"""Part templates = mean gray patch of each part zone over VisA-train normal boards (template way up)."""
import sys
from common import *
from run_app import load_entry
import visa
_, ns = load_entry("entry")
acc, n = {}, {}
for key, t, cls, img in visa.items("train"):
    if cls != "ok" or n.get(t, 0) >= 60: continue
    r = ns["find_board"](img)
    crop, _ = ns["upright"](img, r); sc, kind, fl = ns["which_board"](crop)
    if kind != t or sc < 0.6: continue
    n[t] = n.get(t, 0) + 1
    z = ns["Zones"](img, r, fl)
    for part, zone in ns["ZONES"][t].items():
        p = ns["gray_patch"](z, zone)
        p = (p - p.mean()) / (p.std() + 1e-6)
        if (t, part) in acc and acc[(t, part)][0].shape != p.shape:
            p = cv2.resize(p, acc[(t, part)][0].shape[::-1])
        acc.setdefault((t, part), []).append(p)
print(n, file=sys.stderr)
A = "0123456789abcdefghijklmnopqrstuvwxyz"
print('PARTS = {   # รูปทรงมาตรฐานของแต่ละชิ้นส่วน = ค่าเฉลี่ย golden board ต่อแบบ (VisA ส่วน train) เขียนเป็น "กว้าง:ตัวอักษร"')
for t in ns["ZONES"]:
    print(f'    "{t}": {{')
    for part in ns["ZONES"][t]:
        m = np.mean(acc[(t, part)], 0); m = (m - m.mean()) / m.std()
        q = np.clip(np.round((m + 2.5) / 5 * 35), 0, 35).astype(int)
        print(f'        "{part}": "{m.shape[1]}:{"".join(A[v] for v in q.ravel())}",')
        cv2.imwrite(f"part_{t}_{part}.png", cv2.resize(((m - m.min()) / (m.max() - m.min()) * 255).astype(np.uint8), None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST))
    print("    },")
print("}")
