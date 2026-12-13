"""ภาพตัวอย่าง harsh_suite สำหรับสไลด์: ลำดับเดียวกับ harsh_check.py (seed 7, รูปฝึกเรียงตามลำดับ, N=7)
เก็บ 7 ภาพของการ์ดใบแรก (ภาวะ 0..6) ไม่เขียนตัวหนังสือลงภาพ. รันจาก round2_work/: python -X utf8 ../slides_draft/tools/harsh_tiles.py"""
import sys
from pathlib import Path
sys.path.insert(0, "."); sys.path.insert(0, "../neon/tools")
import numpy as np, cv2, fx_harsh, common
aug = fx_harsh.make("contest+harsh_suite")
rng = np.random.default_rng(7)
out = Path("../slides_draft/img"); want = sys.argv[1] if len(sys.argv) > 1 else None
for key, img in common.practice():
    for i in range(7):
        v = aug.contest_view(img, rng, 1.0)
        if want is None or key == want:
            cv2.imwrite(str(out / f"harsh_{key}_{i}.jpg"), cv2.cvtColor(v, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(key, aug.last_colour[0]); 
    if want is None: break
