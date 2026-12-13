# ทีม 091 อะไรนะ · SIITec Hackathon 2569

**โรงเรียนชลราษฎรอำรุง จังหวัดชลบุรี** · รอบ 1 (ออนไลน์) และรอบชิง 12–13 ธ.ค. 2569 ที่ สจล. (KMITL)

ตรวจแผงวงจรจากกล้อง แล้วบอกผลด้วยไฟบน Arduino ใช้แค่ **OWLv2 + Python + NumPy + OpenCV** (กติกาห้ามเทรนโมเดลและห้ามใช้โมเดลอื่น)
แนวคิดหลักของรอบชิง: **ทำแบบเครื่อง AOI ในโรงงาน** ให้ OWLv2 หาว่าบอร์ดอยู่ตรงไหน แล้วเทียบกับ "บอร์ดต้นแบบ" (golden board) ทีละชิ้นส่วน

> ตัวเลขทุกตัวในไฟล์นี้มีที่มาเป็นไฟล์ log หรือบันทึกในโฟลเดอร์นี้ (ดูคอลัมน์ "ที่มา") ไม่มีตัวเลขที่แต่งขึ้น
> ถ้าตัวเลขใดยังไม่ได้วัดบนตัวส่งสุดท้าย (v8d) จะเขียนบอกไว้ตรงนั้น

English summary: [ท้ายไฟล์](#english-summary) · แผนผังโฟลเดอร์: [`STRUCTURE.md`](STRUCTURE.md)

---

## 1. โจทย์รอบชิง

ภาพแผงวงจร 4 แบบ (จากชุดข้อมูล VisA) พิมพ์บนการ์ดกระดาษ กรรมการสุ่มวาง 10 แผ่นใต้กล้อง USB ระบบต้องบอกว่าชิ้นส่วน **ครบ (OK)** หรือ **ขาด (NG)** และขาดชิ้นไหน ผ่านไฟบน Arduino Uno + Easy Module Shield
รอบทดสอบที่สองมี **ไฟโจมตี**: ผู้จัดถือหลอด RGB ที่เปลี่ยนสีเองใกล้กล้อง

| ผล | ไฟแดง | ไฟ RGB |
|---|---|---|
| OK ชิ้นส่วนครบ | `LED R 0` | `RGB 0 255 0` เขียว |
| NG ตะแกรง HC-SR04 หาย | `LED R 1` | `RGB 255 0 0` แดง |
| NG ชิป IC หาย (HC-SR04 ด้านหลัง) | `LED R 1` | `RGB 0 0 255` น้ำเงิน |
| NG trimpot หรือหลอด IR หาย (โมดูล IR) | `LED R 1` | `RGB 255 255 0` เหลือง |
| NG ช่อง micro USB หาย (FC-75) | `LED R 1` | `RGB 255 0 255` ม่วง |
| ไม่เจอบอร์ด (ทีมเลือกเอง) | `LED R 0` | `RGB 0 0 0` ดับ |

รหัสไฟตามคู่มือการแข่ง หน้า 27 · เกณฑ์ 100 คะแนน: ① ความคิดสร้างสรรค์ของวิธีตรวจ 40 · ② ทดสอบกล้องจริงหน้ากรรมการ 40 (10 แผ่น × ไฟแดงถูก 2 + สี RGB ถูก 2) · ③ นำเสนอและตอบคำถาม 20
ที่มา: [`05_results/notes/RULES_FINAL.md`](05_results/notes/RULES_FINAL.md) (สรุปจากคู่มือของผู้จัด ไม่ได้ใส่คู่มือต้นฉบับ)

---

## 2. วิธีของเรา (pipeline ของตัวส่ง v8d)

แอปของผู้จัดเรียกฟังก์ชันของทีมตามลำดับนี้ทุกภาพ โค้ดทั้งหมดอยู่ใน [`02_finals_entry/v8d_submitted/script.py`](02_finals_entry/v8d_submitted/script.py)

```
กล้อง ─► my_preprocess ─► OWLv2 ─► my_filter ─────────────────────────────► my_control ─► Arduino
         แก้แสงสี         หากรอบ    1) ใช้ขอบกระดาษขาวของการ์ดแก้สีแสง        แปลงผล        ไฟแดง + RGB
         (ถ้าเพี้ยน)       "board"   2) หาพื้นบอร์ด หมุนให้ตั้งตรง แก้ภาพเอียง     เป็นรหัสไฟ
                                    3) เทียบบอร์ดต้นแบบ 4 แบบ × 4 ทิศ (NCC)                    my_draw: วาดกรอบบอร์ด
                                    4) ตรวจทีละชิ้นที่ตำแหน่งของมัน                              ชิ้นที่หาย และสถานะไฟ
                                       (รูปทรง NCC + สี/ความสว่างเทียบพื้นบอร์ด)
                                    5) คะแนนต่ำกว่าเกณฑ์ T = ชิ้นนั้นหาย
```

| ขั้น | ทำอะไร | ทำไม |
|---|---|---|
| `prompts.txt` | หัวข้อเดียว `[board]` 3 คำค้น (คำแรกบอกสีฟ้า อีก 2 คำไม่พูดถึงสี) | ลองให้ OWLv2 แยกแบบบอร์ดเอง ถูกแค่ **2/20** รูปฝึก และหาชิ้นเล็ก (ชิป, trimpot) ไม่เจอ จึงให้ OWLv2 ทำแค่ "บอร์ดอยู่ตรงไหน" ([`05_results/notes/PRESLIDE.md`](05_results/notes/PRESLIDE.md) ตาราง C) |
| `my_preprocess` | วัดสีของจุดสว่างสุดในภาพ ถ้าช่องสีสูงสุด ÷ ต่ำสุด ≥ `CAST_MIN = 1.25` จึงประมาณสีแสงเป็นตารางแล้วแก้ทีละบริเวณ ภาพแสงปกติไม่ถูกแตะ | ไฟโจมตีเพิ่มแสงแค่ช่องสีเดียว (วัดจากรูปจริง: [`05_results/figures_slides/chart1_light_physics.png`](05_results/figures_slides/chart1_light_physics.png)) |
| golden board | ค่ากลาง (median) ของภาพบอร์ดที่ครบทุกชิ้น ฝังเป็นตัวเลขในโค้ด (`TEMPLATES`, `PARTS`) | แบบเดียวกับเครื่อง AOI: รู้ตำแหน่งชิ้นส่วนจากบอร์ดต้นแบบ ไม่ใช่การเทรนโมเดล |
| เกณฑ์ `T` | ตั้งจาก VisA ส่วน train (+ รูปฝึก 20 รูป + ภาพกล้องของทีมเอง) ส่วน **VisA test ไม่ได้ใช้ตั้งค่า** | กราฟแยก OK/NG ต่อชิ้นบน train: [`chart5_threshold_v8d.png`](05_results/figures_slides/chart5_threshold_v8d.png) |
| `my_control` | ส่ง `LED R` + `RGB` ตามตารางข้อ 1 ไม่เจอบอร์ด = ไฟดับ | ตัดสินจากภาพปัจจุบันทุกครั้ง |
| `my_draw` | กรอบบอร์ด, กรอบเหลืองชี้ชิ้นที่หาย, ข้อความ `NO BOARD FOUND` เมื่อหาบอร์ดไม่เจอ | ให้กรรมการเห็นว่าระบบคิดอะไร |

คำอธิบายโค้ดฉบับเต็มพร้อมภาพ: [`03_finals_tools/docs_explain/v8_code_explained.pdf`](03_finals_tools/docs_explain/v8_code_explained.pdf) · คณิตศาสตร์ที่ใช้ (NCC ฯลฯ): [`01_round1/docs/MATH_BEHIND.md`](01_round1/docs/MATH_BEHIND.md)

---

## 3. พัฒนาการทีละรุ่น

ลำดับแบบนักวิทยาศาสตร์: ลอง → พัง → หาว่าทำไม → แก้ตรงจุด → วัดผลบนของจริง
โค้ดทุกรุ่นอยู่ใน [`02_finals_entry/history/`](02_finals_entry/history/)

| รุ่น | เปลี่ยนอะไร | ทำไม | ผล | ที่มา |
|---|---|---|---|---|
| v0 | โค้ดตัวอย่างของผู้จัด (ไม่ได้ใส่ในโฟลเดอร์นี้) | จุดเริ่ม | รูปฝึก 40% · ภาพจำลองหน้างาน 32.5% | `PRESLIDE.md` ตาราง C |
| ทดลอง | ให้ OWLv2 แยกแบบบอร์ดเองจากคำค้น | ดูว่า AI ทำได้แค่ไหน | ถูก **2/20** | `PRESLIDE.md` ตาราง C, `figures/owl_probe.jpg` |
| v2 | กฎสี/รูปทรงด้วย OpenCV | ลองแบบตรง ๆ | รูปฝึก 90% แต่ภาพจำลองหน้างานเหลือ **45.6%** (ขอบการ์ดถูกนับเป็นชิ้นส่วน, ลายตะแกรงหายเมื่อเบลอ) | `PRESLIDE.md`, `figures/why_v2_failed.jpg` |
| v3 | **golden board** + ตรวจทีละชิ้นตามตำแหน่ง (แบบ AOI) | v2 พังเพราะไม่รู้ว่าชิ้นควรอยู่ตรงไหน | VisA test ภาพตรง 100% · จำลองหน้างาน 94.8% (NG 13/14) | `PRESLIDE.md` ตาราง D |
| v4 | Gemini (ชื่อเล่น Neon) เพิ่ม: หาบอร์ดหลายสมมติฐาน, white balance จากขอบกระดาษ, ดึงภาพเอียงให้แบน, โหวตหลายภาพ | ปิดจุดอ่อนของ v3 | VisA test ภาพตรง 1,011/1,011 · จำลองหน้างาน 2,010/2,022 (NG 14/14) · แต่ **ไฟสีจัด 46/140 = 33%** | `READY.md` §1 |
| v5 | `light_fix`: ถ้าแสงสีเพี้ยน ยืดแต่ละช่องสีให้กระดาษกลับเป็นขาว | v4 พังใต้ไฟสีเพราะเทียบบอร์ดต้นแบบด้วยช่องสีฟ้า | ไฟสีจัด 135/140 · ภาพแสงปกติ 3,213 ภาพ ตัวแก้ไม่แตะเลย · แต่รูปมือถือจริง 21/25 มี **บอร์ดเสียหลุดเป็น OK 2 ใบ** | `READY.md` §1 |
| v5b | ตัดสินทั้งภาพเดิมและภาพแก้แสง ภาพไหนเห็นชิ้นหาย = NG | v5 แก้ทั้งภาพด้วยค่าเดียว พื้นโต๊ะกลายเป็นแดงจัด | รูปมือถือ 23/25 NG→OK 0 | `READY.md` §1 |
| v6 / v6c | Gemini: แก้แสงทีละบริเวณ · v6c แก้บั๊ก "สลับการ์ดแล้วภาพแรกยังตอบเหมือนการ์ดก่อน" | ไฟเป็นดวง ไม่ได้ย้อมทั้งภาพเท่ากัน | รูปมือถือ 25/25 · ภาพกล้องจริง × ไฟจำลอง 147/147 · ทดสอบสลับการ์ด 100 คู่ ผิด 0 | `READY.md` §9, §12, §14 |
| v7 | Astra (agent อีกตัว): ตัวตรวจชิ้นส่วนใหม่ | ลองอีกทาง | VisA จำลองหน้างาน 2,018/2,022 แต่ **NG→OK 4** บนแคช 834 เฟรม (การ์ด 20 ใต้ไฟน้ำเงิน/ม่วงชมพู/ฟ้า) | `READY.md` §15 |
| v8 | Gemini (`v8_shield`): ปิดรูของ v7 | บอร์ดเสียหลุดเป็น OK เสีย 4 คะแนนเต็ม | NG→OK บนแคช 834 เฟรม = 0 · VisA จำลองหน้างาน 2,008/2,022 (NG 14/14) ทีมยอมแลกบอร์ดดีถูกตอบเสียเพิ่ม 10 ภาพ | `READY.md` §16 |
| v8c / **v8d** | เพิ่มคอมเมนต์อธิบายที่มาค่าคงที่ ลบคำเกินจริง ลบ `import time` · `my_draw` บอก `NO BOARD FOUND` | กรรมการจำลอง (AI อ่านแค่ JSON) ติว่าอ่านยากและจอไม่บอกตอนหาบอร์ดไม่เจอ | **ตรรกะตัดสินเท่า v8** (เทียบ AST ทุกฟังก์ชันยกเว้น `my_draw`) | `READY.md` §17–18, [`03_finals_tools/judge_sim/`](03_finals_tools/judge_sim/) |

**ตัวที่ส่งจริง = v8d** · `02_finals_entry/v8d_submitted/siitec_round2_091.json` md5 `300901435030129da5a04d7752375bfa` (ส่ง 13 ธ.ค. ~09:15, `READY.md` §19)

---

## 4. ผลลัพธ์ (วัดเองก่อนส่ง)

> หมายเหตุ: v8d ต่างจาก v8 แค่ `my_draw` กับคอมเมนต์ (ผลตัดสินและไฟเหมือนกันทุกภาพตามการเทียบ AST) log หลายชุดด้านล่างจึงวัดบน v8 และระบุไว้

| ชุดทดสอบ | ผล | รุ่นที่วัด | ที่มา |
|---|---|---|---|
| รูปฝึกของผู้จัด 20 รูป ผ่านแอปเต็มทั้งระบบ | **20/20** (OK 8/8, NG 12/12) | v8d | `05_results/notes/READY.md` §19 · `logs/v8_check/practice_clean.log` (v8) |
| รูปฝึก จำลองหน้างาน 8 แบบ × 20 | 160/160 | v8 | `logs/v8_check/practice_contest.log` |
| **VisA train 3,036 ภาพ** (ชุดที่ใช้ตั้งเกณฑ์) | **3,036/3,036** ตัดสินถูกทั้งหมด (NG 24 ภาพ) | v8d | `05_results/figures_slides/sep_v8d/train_v8d.csv` (นับจากคอลัมน์ truth/result) |
| **VisA test 1,011 ภาพ** (ไม่ได้ใช้ตั้งเกณฑ์) | **1,011/1,011** (OK 1,004/1,004, NG 7/7) | v8 | `logs/v8_check/visa_test_clean.log` |
| VisA test จำลองหน้างาน 2,022 ภาพ | 2,008/2,022 (NG 14/14) | v8 (Colab) | `05_results/notes/READY.md` §16 |
| **ไฟสีจัด** (รูปฝึก 20 × ไฟ 7 สี = 140 ภาพ, จำลอง) | **v4 46/140 = 33% → v8 140/140 = 100%** · NG→OK 0 | v4 → v8 | `READY.md` §1 (v4) · `logs/slides_data/light_strong_v8_v5.log` (v8 = แถว `../ENTRY` ตอนรัน) |
| **ภาพกล้องจริงบนขาตั้ง** 21 ภาพ × หลอดไฟจำลอง 7 สี | **147/147** · NG→OK 0 | v8 | `logs/slides_data/rig_light_v8.log`, `logs/v8_check/rig_light.log` |
| ภาพกล้องจริงไม่มีไฟ / หมุน 6 มุม | 21/21 · 36/36 | v8 | `logs/slides_data/rig_normal_v8.log`, `rig_rot_v8.log` |
| รูปมือถือจริง 25 รูป (9 รูปส่องไฟสีจริง) | 25/25 · NG→OK 0 | v8 | `logs/v8_check/real25.log` |
| **ภาพนิ่ง 702 เฟรม** (แสงรบกวนจำลอง 7 ชุด + รูปจริง 22) | **676/702 = 96.3%** · NG→OK **0** · ผิด 26 = ไฟดับ (หาบอร์ดไม่เจอ) 23 + บอร์ดดีตอบเสีย 3 | v8 | `logs/v8_check/cache_pp_v8.log` · `05_results/notes/QA_judge.md` ข้อ 2 |
| วิดีโอต่อเนื่องไฟกะพริบ 3 รอบ × 40 เฟรม | 40 / 38 / 39 · NG→OK 0 | v8 | `logs/v8_check/cache_pp_v8.log` |
| สลับการ์ด 100 คู่ (เว้น 1.05 / 2.5 / 4.4 วิ) | ผิด 0 ทุกระยะ | v8 | `logs/v8_check/swap_*.log` |
| ด่านโหดที่ไม่เกี่ยวกับสี 8 แบบ × 20 | 158/160 · NG→OK 0 | v8 | `logs/slides_data/nm_plain.log` |

`logs/` = [`05_results/logs/`](05_results/logs/) · ตัวเลขบนสไลด์หน้า 10 "4,047/4,047" = train 3,036 + test 1,011

ข้อควรรู้: VisA test มีบอร์ดเสียแค่ 7 ภาพจาก 1,011 "100%" จึงบอกเรื่องบอร์ดเสียได้น้อย ต้องดูคู่กับ "NG 7/7" และชุดภาพจริง

---

## 5. ผลการแข่ง

| หัวข้อ | คะแนน |
|---|---|
| ② ทดสอบกล้องจริงหน้ากรรมการ (40) | **40/40** (ตามที่ทีมแจ้ง ยังไม่มีเอกสารผลอย่างเป็นทางการในโฟลเดอร์นี้) |
| ① ความคิดสร้างสรรค์ของวิธีตรวจ (40) | ___ (ยังไม่ทราบ) |
| ③ นำเสนอและตอบคำถาม (20) | ___ (ยังไม่ทราบ) |
| รวม / อันดับ | ไม่ติดอันดับรางวัล (คะแนนความคิดสร้างสรรค์ยังสู้ทีมอื่นไม่ได้ ตามที่ทีมแจ้ง) |

รอบ 1 (ออนไลน์): **อันดับ 1 คะแนน hidden test** จาก 213 ทีมที่ลงทะเบียน (ตามกราฟที่ผู้จัดประกาศ, ตามที่ทีมแจ้ง)

---

## 6. ข้อจำกัด (ตามจริง)

- **รอบไฟกะพริบเป็นจุดเสี่ยง**: ไฟโจมตีของจริงวัดได้จากรูปมือถือ 9 รูปและคลิปในงานเท่านั้น ที่เหลือเป็นไฟจำลองจากค่าที่วัดได้ ในวิดีโอต่อเนื่องจำลองยังมีภาพที่ตอบไม่นิ่ง (38–40/40 เฟรม) และภาพนิ่ง 702 เฟรมยังหาบอร์ดไม่เจอ 23 เฟรม (ไฟดับ ไม่ใช่ไฟเขียวผิด)
- **ป้ายบนสไลด์หน้า 10 สลับกัน**: เขียนว่า "test 3,036 + train 1,011" ที่ถูกคือ **train 3,036 + test 1,011** (ทีมรู้ก่อนนำเสนอและตอบด้วยปาก ไม่ได้แก้ไฟล์ส่ง)
- log ส่วนใหญ่วัดบน v8 ไม่ใช่ v8d (ตรรกะตัดสินเท่ากันตามการเทียบ AST, v8d วัดซ้ำเองแค่รูปฝึก 20/20, VisA train และ fuzz)
- VisA test ไม่ใช่ชุดที่ไม่เคยแตะ 100%: ตัวแก้ "กรอบ OWLv2 ครอบไม่ครบ" ใน v4 เจอจากการดูภาพ test 8 ภาพ (`PRESLIDE.md` ตาราง D)
- รูปมือถือ 25 รูปเป็นชุดที่ agent เห็นตอนพัฒนา จึงไม่ใช่ชุดที่ไม่เคยเห็น · เกือบทั้งหมดเป็นการ์ด NG
- v8 แลกบอร์ดดีถูกตอบเสียเพิ่ม 10 ภาพ (VisA จำลองหน้างาน) เพื่อปิดบอร์ดเสียหลุดเป็น OK
- ยังไม่ได้ทดลองปิด OWLv2 และยังไม่ได้ปิดกฎตรวจซ้ำทีละตัว (ablation) ครบทุกตัว
- แสงสะท้อนเป็นดวงขาวบนการ์ดยังเป็นจุดอ่อน (แสงสะท้อน + เงาจำลองบน VisA test ได้ 953/1,011 วัดบนรุ่นก่อน v5 ยังไม่ได้วัดซ้ำบน v8, `READY.md` §1)

---

## 7. วิธีรัน

ต้องมี repo ของผู้จัด (ไม่ได้ใส่ไว้ในนี้): <https://github.com/SIITec-Hackathon-2026/round2> (เปิดผ่าน Colab ได้จาก README ของผู้จัด)

1. **ในแอปของผู้จัด (Colab T4 หรือในเครื่อง)**: เปิด `round2.ipynb` → ▶ → ใส่ชื่อทีม → กด **เปิด** เลือก `02_finals_entry/v8d_submitted/siitec_round2_091.json` → Run → กดเชื่อม Arduino
2. **ในเครื่องบน Intel Arc (ไม่มี NVIDIA)**: `03_finals_tools/local_arc/start_arc.bat` (ต้องวาง `round2_official/` ไว้ข้าง ๆ แบบโครงสร้างเดิม)
3. **วัดผลเอง**: `03_finals_tools/round2_work/evaluate.py` + `visa.py` (ต้องดาวน์โหลด VisA เอง) ดูคำสั่งใน `05_results/notes/READY.md` §6

หมายเหตุ: สคริปต์หลายตัวมี path ตายตัวแบบเครื่องแข่ง (`D:/siit hack/final_kit_2/...`) ต้องแก้ path ก่อนรันที่อื่น · รัน Python ด้วย `python -X utf8` (มีชื่อไฟล์ภาษาไทย)

---

## 8. รอบ 1 (ย่อ)

โจทย์: ตรวจตำหนิบนชิ้นงาน (ขวด, เฮเซลนัท, น็อตโลหะ; ชุดข้อมูล MVTec AD) ด้วย OWLv2 และให้ OpenCV ทำได้แค่ **เลือก** กรอบของ OWLv2
ตัวส่ง v9 ได้ **0.994** บน Colab T4 (126 TP / 0 FP / 2 FN) · ภาพหมุน 5 แบบเฉลี่ย 0.912 · ภาพใหม่ที่ล็อกไว้ได้ 0.664 (บทเรียน: จูนพอดีชุดฝึกเกินไป ถ้าเริ่มใหม่จะล็อกภาพทดสอบก่อนเขียนกฎข้อแรก)
ที่มา: [`01_round1/presentation/PRESENTATION.md`](01_round1/presentation/PRESENTATION.md), [`01_round1/submit_v9/LOG.md`](01_round1/submit_v9/LOG.md) · รายละเอียด: [`01_round1/README.md`](01_round1/README.md)

---

## 9. การใช้ AI ช่วย

ทีมใช้ Claude (Anthropic) และ Gemini (Google; ชื่อเล่น Neon, และ agent ชื่อ Astra) ช่วยคิดการทดลอง เขียนโค้ด ทำกราฟ และตรวจผล ทีมเป็นคนตั้งโจทย์ ตัดสินใจเลือกรุ่น และสั่งให้รันซ้ำก่อนเชื่อตัวเลข งานของแต่ละ agent อยู่ใน [`04_ai_agents/`](04_ai_agents/) ไฟล์ที่ส่งแข่งใช้แค่ OWLv2 + NumPy + OpenCV

---

## 10. เครดิตและสัญญาอนุญาตของข้อมูล

- **VisA** (รอบชิง): Amazon, <https://github.com/amazon-science/spot-diff> · ข้อมูลใช้สัญญาอนุญาต **CC BY 4.0**
  Yang Zou, Jongheon Jeong, Latha Pemula, Dongqing Zhang, Onkar Dabeer. *SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation*. arXiv:2207.14315 (ECCV 2022)
  ภาพในโฟลเดอร์นี้ที่มาจาก VisA (ภาพตัวอย่าง, ภาพพิมพ์บนการ์ดที่ทีมถ่ายเอง, golden board ที่เฉลี่ยจากภาพ) ถูกย่อ/ครอป/ถ่ายซ้ำ ไม่ได้ใส่ชุดข้อมูลเต็ม
- **MVTec AD** (รอบ 1): © MVTec Software GmbH, สัญญาอนุญาต **CC BY-NC-SA 4.0** (ห้ามใช้เชิงพาณิชย์)
  Bergmann et al., *The MVTec Anomaly Detection Dataset*, IJCV 2021 · *MVTec AD*, CVPR 2019
  ภาพตัวอย่างใน `01_round1/` (กราฟ, ภาพนิ่งจากคลิป) เป็นงานดัดแปลง จึงแจกภายใต้ CC BY-NC-SA 4.0 เช่นเดียวกัน
- **OWLv2**: Google (Minderer et al., *Scaling Open-Vocabulary Object Detection*, 2023) ผ่าน Hugging Face Transformers
- โจทย์ โค้ดแอป firmware และรูปฝึกของผู้จัด: [round1](https://github.com/SIITec-Hackathon-2026/round1) · [round2](https://github.com/SIITec-Hackathon-2026/round2) (ไม่ได้ใส่ในนี้)
- โลโก้ SIITec / KMITL เป็นของผู้จัดงาน (ไฟล์โลโก้เอาออกจาก repo นี้แล้ว มีเฉพาะใน PDF สไลด์ที่ส่งจริง)

---

## English summary

**Team 091 "อะไรนะ" (Chonradsadornumrung School, Chonburi, Thailand) — SIITec Hackathon 2026, finals at KMITL, 12–13 Dec 2026.**

Task: printed photos of 4 PCB types (VisA dataset) are placed under a USB camera; decide OK / NG and which part is missing, and signal it on an Arduino (red LED + RGB colour). Only OWLv2 + Python/NumPy/OpenCV were allowed; no training, no other models. A second test round shines a colour-cycling RGB bulb at the camera.

Approach (like factory **AOI**): OWLv2 finds only *where the board is* (prompt `[board]`; asking OWLv2 to tell board types apart was right on 2/20 practice pictures). OpenCV then white-balances using the white paper border, straightens the board, matches it against a **golden board** (median of good boards) in 4 types × 4 orientations, and checks each part at its known position with NCC shape + colour/brightness relative to the board itself. A per-channel, region-wise colour-cast correction handles the attack light (the light adds one colour channel; measured from real photos). Thresholds were set on VisA *train*; VisA *test* was not used for tuning.

Submitted entry: **v8d** (`02_finals_entry/v8d_submitted/`, JSON md5 `300901435030129da5a04d7752375bfa`). Its decision logic equals v8 (AST-compared); v8d only adds comments and a "NO BOARD FOUND" overlay.

Measured before submission (logs in `05_results/logs/`): practice 20/20 through the full app (v8d) · VisA train 3,036/3,036 (v8d) · VisA test 1,011/1,011, NG 7/7 (v8) · strong colour light on practice × 7 colours: v4 33% → v8 100% · real camera rig × 7 simulated bulb colours 147/147, missed-defect (NG→OK) 0 · 702 still frames under disturbances 676/702 (96.3%), NG→OK 0.

Result: real-camera test **40/40** (as reported by the team); creativity, presentation and ranking: not yet known.

Limitations: the flickering-light round remains the riskiest part (simulated, not fully measured live); slide 10 swaps the train/test labels (correct: train 3,036 + test 1,011); most logs were measured on v8, not v8d.

Data credits: VisA (Amazon, CC BY 4.0), MVTec AD (CC BY-NC-SA 4.0, round 1). Organizer code and data are not included; see links above.
