"""Build a self-contained Colab notebook that runs the VisA test check (evaluate.py) for one entry on a T4.
python -X utf8 colab_visa/build_notebook.py <entry folder> <out.ipynb>
The notebook carries our eval code + the entry inside it (base64 zip); Colab downloads VisA itself from the
official VisA S3 link (public dataset, CC BY 4.0) and keeps only pcb1-4."""
import sys, io, zipfile, base64, json, hashlib
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
entry, out = Path(sys.argv[1]), Path(sys.argv[2])

EV = '''"""evaluate.py on Colab (CUDA) with a progress line every 100 pictures."""
import sys, runpy, time
from unittest import mock
for m in ("ipywidgets", "IPython", "IPython.display"):
    sys.modules[m] = mock.MagicMock()
sys.path.insert(0, ".")
import common, run_app
_o = common.sio.Owl
common.sio.load_owl = lambda device=None: _o(device="cuda")
_run, _n, _t0 = run_app.run_one, [0], time.time()
def run_one(*a, **k):
    r = _run(*a, **k)
    _n[0] += 1
    if _n[0] % 100 == 0:
        print(f"  ... {_n[0]} pictures, {time.time() - _t0:.0f} s", flush=True)
    return r
run_app.run_one = run_one
sys.argv = ["evaluate.py"] + sys.argv[1:]
runpy.run_path("evaluate.py", run_name="__main__")
'''

buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for f in ("siitec_io.py", "siitec_app.py"):
        z.write(KIT / "round2_official" / f, f"final_kit_2/round2_official/{f}")
    for f in ("common.py", "evaluate.py", "aug.py", "run_app.py", "visa.py"):
        z.write(KIT / "round2_work" / f, f"final_kit_2/round2_work/{f}")
    z.writestr("final_kit_2/round2_work/ev_colab.py", EV)
    for f in ("script.py", "prompts.txt"):
        z.write(entry / f, f"final_kit_2/entry/{f}")
b64 = base64.b64encode(buf.getvalue()).decode()
md5 = hashlib.md5((entry / "script.py").read_bytes()).hexdigest()


def md(*lines):
    return {"cell_type": "markdown", "metadata": {}, "source": "\n".join(lines)}


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}


cells = [
    md(f"# ตรวจ VisA test บน Colab · ทีม 091 · entry md5 `{md5[:8]}`",
       "",
       "1. Runtime → Change runtime type → **T4 GPU** → Save",
       "2. Runtime → **Run all** (Ctrl+F9)",
       "3. เซลล์ 2 ดาวน์โหลด VisA จากลิงก์ทางการ (~1.9 GB, ปกติ 2–5 นาที) แล้วเก็บแค่ pcb1–4",
       "4. เซลล์ 4 คือ **แบบแข่ง 2,022 ภาพ** (ขึ้นความคืบหน้าทุก 100 ภาพ) · เซลล์ 5 ภาพปกติ 1,011 ภาพ (ไม่บังคับ)",
       "5. ส่งบรรทัดผลสุดท้ายให้ Claude (บรรทัดที่ขึ้นต้นด้วย `../entry test N=...` และบรรทัด wrong / bad)",
       "",
       "ห้ามกด Save in GitHub · ไม่มี API key ในไฟล์นี้"),
    code("# 1) แตกโค้ดของทีม + ตัว entry ที่ฝังอยู่ในไฟล์นี้\n"
         "import base64, io, zipfile, hashlib, os\n"
         f"B64 = '{b64}'\n"
         "zipfile.ZipFile(io.BytesIO(base64.b64decode(B64))).extractall('/content/kit')\n"
         "print('entry md5', hashlib.md5(open('/content/kit/final_kit_2/entry/script.py','rb').read()).hexdigest())\n"
         "!nvidia-smi --query-gpu=name --format=csv,noheader"),
    code("# 2) ดาวน์โหลด VisA (ชุดข้อมูลสาธารณะ) เก็บเฉพาะ pcb1-4\n"
         "import os, glob\n"
         "os.makedirs('/content/visa_dl', exist_ok=True)\n"
         "if not glob.glob('/content/visa_dl/**/pcb4/image_anno.csv', recursive=True):\n"
         "    !wget -q -O - https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar | tar -x -C /content/visa_dl --wildcards '*pcb1/*' '*pcb2/*' '*pcb3/*' '*pcb4/*'\n"
         "anno = glob.glob('/content/visa_dl/**/pcb1/image_anno.csv', recursive=True)\n"
         "assert anno, 'ดาวน์โหลด VisA ไม่สำเร็จ'\n"
         "root = os.path.dirname(os.path.dirname(anno[0]))\n"
         "os.makedirs('/content/kit/final_kit_2/visa', exist_ok=True)\n"
         "if not os.path.exists('/content/kit/final_kit_2/visa/raw'):\n"
         "    os.symlink(root, '/content/kit/final_kit_2/visa/raw')\n"
         "print('VisA root', root, sorted(os.listdir(root)))"),
    code("# 3) ตรวจว่าแบ่งชุด test ได้เหมือนเครื่องทีม (ต้องได้ 1011 ภาพ: OK 1004, NG 7)\n"
         "%cd /content/kit/final_kit_2/round2_work\n"
         "import sys; sys.path.insert(0, '.')\n"
         "import visa, collections\n"
         "t = visa.split()['test']\n"
         "c = collections.Counter(r[2] == 'ok' for r in t)\n"
         "print(len(t), 'OK', c[True], 'NG', c[False])\n"
         "assert (len(t), c[True], c[False]) == (1011, 1004, 7), 'ชุด test ไม่ตรงกับเครื่องทีม'"),
    code("# 4) VisA test แบบแข่ง: 1011 ภาพ x 2 มุมมองจำลองกล้องจริง = 2022 (seed 7 เหมือนเครื่องทีม)\n"
         "%cd /content/kit/final_kit_2/round2_work\n"
         "!python -u ev_colab.py ../entry test 2 1"),
    code("# 5) (ไม่บังคับ) VisA test ภาพปกติ 1011 ภาพ\n"
         "%cd /content/kit/final_kit_2/round2_work\n"
         "!python -u ev_colab.py ../entry test 1 0"),
]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                    "kernelspec": {"display_name": "Python 3", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 0}
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(out, f"{out.stat().st_size/1e3:.0f} kB", "entry md5", md5)
