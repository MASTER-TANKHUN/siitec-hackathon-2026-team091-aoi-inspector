# Astra v7 · ทีม 091 อะไรนะ

1. รุ่นที่ผ่านการตรวจคือ [v7_astra_n](candidates/v7_astra_n/) เปิดในแอปด้วย [JSON](candidates/v7_astra_n/siitec_round2_091_v7.json)
2. ภาพเดี่ยว v7 ถูก 970/973 เทียบ v6c 956/973 แก้ได้ 14 ภาพโดยไม่มีภาพที่เสียเพิ่ม ทั้งคู่ไม่ปล่อยบอร์ดเสียเป็นเขียว
3. บนภาพแท่นและภาพมือถือทั้งคู่ถูกครบ สลับการ์ด 100 คู่ที่ 3 ช่วงเวลาก็เสมอกัน จุดที่ v7 ดีขึ้นคือแสงสีและแสงสะท้อนจำลอง
4. ชุด train ได้ 3,036/3,036 เท่า v5 หลังแก้กรอบชิปจากข้อผิดพลาดสองภาพแล้วตรวจซ้ำทุกภาพที่เข้ากฎใหม่ ผลนี้ใช้พัฒนาแล้ว
5. ยังพลาดแสงสะท้อน 2 ภาพและไฟขาวจัด 1 ภาพ ต้องให้ Claude ตรวจ VisA test กล้องจริง และ Arduino ก่อนตัดสินใจส่ง

## เทียบกับ v6c ที่แก้การโหวตแล้ว

| ชุด | v5 | v5b | v6 Neon | v6c | v7 |
|---|---:|---:|---:|---:|---:|
| clean /20 | 20 | 20 | 20 | 20 | 20 |
| contest /160 | 160 | 160 | 160 | 160 | 160 |
| mild /140 | 140 | 137 | 140 | 140 | 140 |
| strong /140 | 135 | 135 | 139 | 139 | 140 |
| glare + shadow /160 | 153 | 153 | 154 | 154 | 158 |
| Astra spot /160 | 132 | 132 | 150 | 150 | 159 |
| โทรศัพท์ /25 | 21 | 23 | 25 | 25 | 25 |
| แท่นจริง /20 | 20 | 20 | 20 | 20 | 20 |
| หลอดจำลอง /140 | 132 | 132 | 140 | 140 | 140 |
| ภาพเดี่ยวรวมภาพซ้ำ 05 และไฟอีก 7 สี /973 | 921 | 920 | 956 | 956 | 970 |
| NG→OK ใน 973 เฟรม | 7 | 5 | 0 | 0 | 0 |
| รอบจำลอง 1 วินาที ตอบถูกครั้งแรกในห้อง /10 | 7 | 7 | 6 | 10 | 10 |
| รอบจำลอง 1 วินาที ตอบถูกครั้งแรกใต้ RGB /10 | 8 | 8 | 6 | 9 | 10 |
| VisA train clean /3,036 | 3,036 | — | — | 3,033 | 3,036 |

[ผลหลัก](scratch/replay_SHFIMN/metrics.json) · [เทียบ v6c แบบจับคู่](scratch/compare_v6c_n/summary.json) · [ทุกชุดของ v6c](scratch/compare_v6c_n/metrics.json) · [คำสั่งไฟตามเวลา v6c](scratch/compare_v6c_n/events.json) · [ผลตามเวลา v7](scratch/replay_SHFIMN/events.json) · [บันทึกรายรอบ](results.jsonl)

ยืนยัน v6c MD5 `0a675e06acfe9fa6a7d4c42d88558af9` แก้การรีเซ็ตโหวต ผลภาพเดี่ยวตรง v6 ทุกเฟรม ส่วน [swap_test.py เดิม](../real_photos/swap_test.py) ใช้กรอบ Arc ที่ตรวจ hash ภาพเข้าและ prompt แล้ว ภาพเก่า 3 ครั้ง → ใหม่ 3 ครั้ง ครบทุกคู่ชนิดเดียวกัน 100 คู่ ทั้ง v6c และ v7 ผิด 0 คู่ในคำตอบแรกและทั้งสามคำตอบที่ [1.05](scratch/compare_v6c_n/swap_1.05.log), [2.5](scratch/compare_v6c_n/swap_2.5.log) และ [4.4 วินาที](scratch/compare_v6c_n/swap_4.4.log) โปรแกรมนี้เลือกรูป 05 ตามลำดับชื่อไฟล์ จึงใช้รูป 05_OK_1 ต่างจากชุดหลักที่ใช้ shot_001

ในชุดจำลองที่เพิ่มสีขาวเข้าไปในวงจร RGB พบ v6c ค้างเขียวครั้งเดียวหลังเปลี่ยน 08_OK → 03_NG ใต้ไฟแดง เฟรม 636 บันทึก held เป็นจริง v7 ตอบ IR ถูก [การเรียก callback ตรงซ้ำอีกครั้ง](scratch/compare_v6c_n/direct.json) ยืนยันอาการนี้ ขณะรออนุมานไฟเดิมยังติดได้ทั้งสองรุ่น

## ที่มาของผล train และข้อจำกัด

* รอบเดียวบน GPU ได้ [v5 3,036 กับ SHFIM 3,034](scratch/v7_astra_train.json) รุ่นแรกจึงไม่ผ่าน ส่วน [v6c 3,033](scratch/compare_v6c/train_v6c.json) ใช้กรอบจากภาพเข้าเดียวกันทุกพิกเซล
* เพิ่ม N ใน SHFIMN เฉพาะเมื่อกำลังจะตัดสินว่าชิปหายใต้แสงใกล้ปกติ ตรวจกรอบใหม่บนภาพดิบ ต้องได้ตำแหน่งบอร์ดเดิมที่คะแนนดีขึ้นและทั้งเนื้อชิปกับแม่แบบผ่านครบ 3 ตัว ห้ามล้างผลที่พบขาและพื้นช่องว่างชัดเจน [กฎที่เพิ่ม](scratch/neutral_ic.py)
* [ตรวจผลเฉพาะส่วนที่แก้](scratch/v7_astra_n_train.json) เรียกโค้ดใหม่ครบ 6 ภาพที่แจ้ง IC รวม 4 ภาพที่ชิปหายจริงและภาพดี 2 ภาพที่เคยพลาด ใช้ผลเดิม 3,030 ภาพที่ไม่เข้าทางนี้หลังตรวจความต่างซอร์ส ตัวเลข 3,036 เป็นผลรวมบนข้อมูลพัฒนา มีการแก้ตามความผิดพลาดบน train และไม่ได้รัน GPU รอบสอง
* [ผลตรวจแพ็กสุดท้าย](scratch/v7_astra_n_audit.json) · [ไฟล์ส่งเข้าแอป](candidates/v7_astra_n/siitec_round2_091_v7.json) · [รายงาน](REPORT.md) · SHA256 ของ script.py คือ `b3563e331ac07f9fd0cab3cbf5861655888da350abc8d67d3a35ef3310ef1ae2`

## ก่อนใช้หน้างาน

แพ็กจริงได้ [618/620](scratch/logs/step_verify.log) พลาดบอร์ดดี 2 ครั้งที่แสงสะท้อนทับหลอด IR หรือตะแกรง อีกชุดหนึ่งไฟขาวจำลองทำให้หาบอร์ดเสียไม่เจอ 1 ครั้งจึงดับไฟ ค่า my_filter มัธยฐาน 69.9 ms บนภาพเดี่ยวทั้งหมด เวลารวมโมเดลประมาณ 1.11 วินาทีต่อเฟรม ตรวจภาพย่อล่าสุดก่อนอ่านไฟ การเลิกโหวตข้ามภาพอาจทำให้ผลเปลี่ยนไวเมื่อแสงกะพริบ

## คำสั่งทำซ้ำ

รันจาก PowerShell บนเครื่องเดิม ใช้ข้อมูลต้นทางและแคชที่ตรวจ hash แล้ว ขั้น gpu, verify และ train ล็อกคิวเอง [ประวัติคิว](scratch/gpu_queue.log) ขั้น verify และ train ข้ามส่วนที่ตรวจเสร็จแล้ว เก็บการตรวจ train ไว้ครั้งเดียวสำหรับรุ่นที่คัดเลือก

```powershell
Set-Location -LiteralPath 'D:\siit hack\final_kit_2\astra'
python -B -u -X utf8 scratch/big_shot.py --stage check
python -B -u -X utf8 scratch/big_shot.py --stage gpu --owner astra --seed 7
python -B -u -X utf8 scratch/big_shot.py --stage replay --flags SHFIM
python -B -u -X utf8 scratch/big_shot.py --stage report --flags SHFIM
python -B -u -X utf8 scratch/rig_switch.py SHFIM
python -B -u -X utf8 scratch/big_shot.py --stage verify --owner astra --flags SHFIM --build v7_astra
python -B -u -X utf8 scratch/big_shot.py --stage train --owner astra --flags SHFIM --build v7_astra
python -B -u -X utf8 scratch/compare_train_c.py
python -B -u -X utf8 scratch/big_shot.py --stage replay --flags SHFIMN
python -B -u -X utf8 scratch/big_shot.py --stage report --flags SHFIMN
python -B -u -X utf8 scratch/big_shot.py --stage verify --owner astra --flags SHFIMN --build v7_astra_n
python -B -u -X utf8 scratch/ic_delta.py
python -B -u -X utf8 scratch/compare_c.py --revised
python -B -u -X utf8 scratch/confirm_seq.py --revised
python -B -u -X utf8 scratch/rig_switch.py SHFIMN
python -B -u -X utf8 scratch/big_shot.py --stage audit --flags SHFIMN --build v7_astra_n
```

หากเริ่มจากที่ไม่มีไฟล์เตรียมข้อมูล ให้รัน `python -B -X utf8 scratch/big_shot.py --stage prepare --seed 7` และ `python -B -X utf8 -c "import sys;sys.path.insert(0,'scratch');import big_shot as b;b.anchor_setup()"` ก่อน check ดู [แผน](PLAN.md) และ [ข้อมูลรายรอบ](results.jsonl)
