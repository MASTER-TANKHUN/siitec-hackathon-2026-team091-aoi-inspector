# 03_finals_tools: เครื่องมือที่ทีมสร้างระหว่างรอบชิง

| โฟลเดอร์ | ทำอะไร |
|---|---|
| `round2_work/` | ชุดเครื่องมือหลัก: `visa.py` (ป้ายใหม่ของ VisA ให้ตรง 4 สีของโจทย์ + แบ่ง train 75% / test 25% seed 0), `aug.py` (จำลองการ์ดพิมพ์ใต้เว็บแคม), `run_app.py` (รันลำดับเดียวกับแอปผู้จัด), **`evaluate.py`** (วัดผล), `make_tmpl2.py` / `make_parts.py` (สร้าง golden board และรูปทรงชิ้นส่วนจาก VisA train), `featset.py` + `thresh.py` (ตั้งเกณฑ์), `make_json.py`, `logs/`, `results.jsonl` · คู่มือ `KIT_README.md` |
| `real_photos/` | ภาพกล้องจริงบนขาตั้งที่ทีมถ่าย 21 ภาพ + `labels.json`, `light_sim.py` (หลอดไฟจำลองจากค่าที่วัด), `run_rig.py`, `run_rig_light.py`, `run_slop_crop.py` (รูปมือถือ), `swap_test.py` (ทดสอบสลับการ์ด), ภาพจำลองไฟ `sim_bulb_rig_*`, ภาพแอปจริง |
| `capture_app/` | หน้าเว็บถ่ายภาพจากกล้องเก็บเป็นชุดทดสอบ |
| `snap_app/` | แอปถ่ายครั้งเดียว ลำดับเดียวกับแอปผู้จัด + ต่อ Arduino เอง (ใช้ตรวจตอนที่แอปผู้จัดในเครื่องมีปัญหา Serial timeout) |
| `local_arc/` | รันแอปผู้จัดบน Intel Arc (torch XPU) โดยไม่แก้ไฟล์ผู้จัด + `ev_arc.py` |
| `colab_visa/` | notebook วัด VisA test แบบจำลองหน้างานบน Colab |
| `judge_sim/` | "กรรมการจำลอง": prompt ให้ AI อ่านแค่ JSON แล้วให้คะแนน + ผล (ที่มาของการแก้ v8c/v8d) |
| `docs_explain/` | อธิบายโค้ด v8 ทีละส่วนพร้อมภาพ (HTML + PDF) |

ทุกสคริปต์ต้องมี repo ผู้จัด (`round2_official/`) และ VisA (`visa/raw/pcb1–4`) วางตามโครงสร้างเดิม `final_kit_2/` ซึ่งไม่ได้ใส่ในนี้ หลายตัวมี path ตายตัว `D:/siit hack/final_kit_2/...`
ภาพการ์ดในโฟลเดอร์นี้เป็นภาพ VisA ที่ผู้จัดพิมพ์และทีมถ่ายเอง (VisA: Amazon, CC BY 4.0)
