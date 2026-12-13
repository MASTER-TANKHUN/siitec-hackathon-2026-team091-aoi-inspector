"""รวม cvlib เข้าไปในสคริปต์เป็นไฟล์เดียว แล้วตรวจกติการอบ 1 (imports, ชื่อไฟล์, มี my_filter/my_draw)

ใช้: python -X utf8 10_finals/toolkit/bundle.py script_dev.py script.py
บรรทัดใน script_dev.py ที่มีคำว่า @CVLIB จะถูกแทนด้วยฟังก์ชันทั้งหมดของ cvlib.py (ตัด docstring และ import ซ้ำออก)
"""
import ast
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALLOWED = {"math", "numpy", "cv2"}


def cvlib_body():
    src = (HERE / "cvlib.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    start = tree.body[0].end_lineno if isinstance(tree.body[0], ast.Expr) else 0   # ข้าม docstring
    lines = src.splitlines()[start:]
    body = [l for l in lines if not re.match(r"^(import|from)\s", l)]
    return "# ---- cvlib (10_finals/toolkit/cvlib.py) ----\n" + "\n".join(body).strip() + "\n# ---- end cvlib ----\n"


def check(src):
    """คืน list ของปัญหา (ว่าง = ผ่าน)"""
    problems = []
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods = [(node.module or "").split(".")[0]]
        else:
            continue
        bad = [m for m in mods if m not in ALLOWED]
        if bad:
            problems.append(f"บรรทัด {node.lineno}: import {bad} ไม่อยู่ในที่อนุญาต {sorted(ALLOWED)}")
    names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    for fn in ("my_filter", "my_draw"):
        if fn not in names:
            problems.append(f"ไม่มีฟังก์ชัน {fn}")
    for m in re.finditer(r"[\w\-]+\.(jpg|jpeg|png|bmp)|train_\d{3,}|test_\d{3,}|dev_\d{3,}", src, re.I):
        problems.append(f"พบสิ่งที่ดูเหมือนชื่อไฟล์/รหัสภาพ: {m.group(0)!r} (ห้ามจำภาพ)")
    return problems


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src = Path(sys.argv[1]).read_text(encoding="utf-8")
    lines = src.splitlines()
    hit = [i for i, l in enumerate(lines) if "@CVLIB" in l]
    if len(hit) > 1:
        sys.exit("พบ @CVLIB มากกว่า 1 บรรทัด")
    if hit:
        lines[hit[0]] = cvlib_body()
    out = "\n".join(lines) + "\n"
    problems = check(out)
    Path(sys.argv[2]).write_text(out, encoding="utf-8", newline="\n")
    print(f"เขียน {sys.argv[2]} ({len(out.splitlines())} บรรทัด, cvlib {'รวมแล้ว' if hit else 'ไม่ได้ใช้'})")
    if problems:
        print("ไม่ผ่านกติกา:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("ผ่านกติกา: import แค่ math/numpy/cv2, มี my_filter/my_draw, ไม่พบชื่อไฟล์")


if __name__ == "__main__":
    main()
