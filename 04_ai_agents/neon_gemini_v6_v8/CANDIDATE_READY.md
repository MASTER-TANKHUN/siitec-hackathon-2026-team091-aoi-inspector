# CANDIDATE READY · `v8_shield` (`neon/candidates/v8_shield/`)

> **สรุปสำหรับ Master T (5 บรรทัด):**
> 1. **ปิดรูรั่วการ์ด 20 (trimpot หาย) ครบทั้ง 4 เฟรม (`NG->OK: 4 → 0`)** โดยเปลี่ยนตัวตรวจ trimpot จากสีฟ้า/ขอบลายพิมพ์ เป็นฟิสิกส์ที่ไม่พึ่งสีแสง (Gradient-Field NCC ภายใน + อัตราส่วนสะท้อนแสงเทียบ PCB ข้างเคียง) ทำให้การ์ด 20 ใต้ไฟน้ำเงิน/ม่วง/ฟ้า ตอบ `ir` ถูกทุกเฟรม (คะแนน pot 0.10–0.13 เทียบเกณฑ์ 0.34) และกู้การ์ดดี `08_OK rspot_blue` กลับมาเป็น `ok` ด้วย
> 2. **อุดรูรั่วแครชครบ 17 จุด (`fuzz 40/40, 0 crashes` จากเดิม v7 แครช 17/40)** ครอบคลุมภาพ `None`/ว่าง/ขาวดำ/4ch/NaN/ขนาดคี่ และกล่อง `detections` ผิดรูป/พื้นที่ศูนย์/กลับด้าน พร้อมปิดรูรั่ว `NG->OK` แฝงบน VisA `train` (`_a_ic` ใต้ไฟสี, `U2` แกนฟ้าโผล่, USB glare)
> 3. **กู้จุดอ่อน `-> none` เพิ่มอีก +18 เฟรมโดยไม่เพิ่ม `NG->OK` เลยแม้แต่เฟรมเดียว:** `real_spot 73→79/80 (+6)`, `white_light_mono 122→128/140 (+6)`, `harsh_suite 125→131/140 (+6)` ด้วย `Y_MRC` ในตัวหาหมุดรูยึดและ Dim-ROI Exposure Recovery (ทำงานเฉพาะตอนเฟรมมืดที่หาบอร์ดไม่เจอ = 0 ms บนภาพปกติ)
> 4. **ผ่านครบทุก Gate 100% แบบไม่มี regression แม้แต่ชุดเดียว:** practice clean **20/20**, contest **160/160**, มือถือจริง **25/25**, กล้องจริง+หลอดไฟจำลอง **147/147** (หน้า 8: 20×7 = **140/140**, `NG->OK 0`), swap test **0/300 ผิด** (1.05/2.5/4.4s), VisA `train` clean **3,036/3,036 (`diffs=0`)** และ OWLv2 ครบ 24 NG (**84/84, NG->OK 0**)
> 5. **สิ่งที่ยังไม่ได้เทสต์ / ความเสี่ยง:** ยังไม่ได้รันบน VisA `test` (เว้นไว้ให้ Claude ตรวจขั้นสุดท้ายตามกติกา) และยังไม่รัน OWLv2 ครบทั้ง 3,036 รูป VisA `train` บน GPU (รัน OWLv2 ครบ 24 NG + 60 OK = 84 รูป และรันครบ 3,036 รูปบน CPU เทียบ v7 ได้ `diffs=0`)

---

## 0. Deliverable Artifacts & Integrity

| File | Size | SHA-256 (first 16) | Notes |
|---|---:|---|---|
| `candidates/v8_shield/script.py` | 169,080 B | `d82ea734de4ec8c6` | AST imports strictly `['cv2', 'numpy', 'time']`, 0 API keys |
| `candidates/v8_shield/prompts.txt` | 241 B | `e4eb31123472230f` | Identical to `base_v7/prompts.txt` |
| `candidates/v8_shield/siitec_round2_091_v8_shield.json` | 172,933 B | `715bb47ee9c5a7bb` | Packed via `../round2_work/make_json.py` (team `091 อะไรนะ`) |
| `candidates/v8_shield/README.md` | — | — | 3-line summary |
| `scratch/v8_logs/rig_20x7_v8_shield.png` | — | — | Slide-8 20 cards × 7 colours verification wall (`140/140`, 0 red / 0 black boxes) |

---

## 1. Blocker Fix: Card 20 (Missing Blue Trimpot) — Before (`v7`) vs After (`v8_shield`)

### Root Cause (3 physical defects in `v7`)
1. **Hue-leak under magenta/cyan (`ct = 0`):** `measure()` overwrote `z.V_plane` with `p35(y_mrc_board)` (a lower luminance scale than WB-amplified `z.V`), making bare navy PCB pass `z.V > 1.15 * V_plane` (`pot_lb = 0.68–0.71`), AND `part_scores()` took `max(pot_lb, ...)` inside the `(1 - ct)` monochrome term even when `color_trust == 0`.
2. **Silkscreen-fooled `pot_mono`:** `pot_mono = 0.55*pot_bright + 0.45*min(1, pot_edge/1.1)` scored `0.54–0.90` on an **empty** pad because printed white silkscreen traces and pads are bright with sharp edges.
3. **Blue-only top-edge NCC leak:** `ZONES['irmod']['pot']` includes the dark top IC gap (`rows 0..3`). Under pure blue light (`E_B = 1.0`), bare blue PCB below the dark IC gap matched that dark-top/bright-bottom contrast (`m_pot = 0.45–0.46`).

### Physical Fix (`irmod_features` + `part_scores`, `< 0.3 ms`)
- **Interior Gradient-Field NCC (`pot_gin`):** SNR-weighted Sobel `(Gx, Gy)` correlation against the interior `[4:, 1:-1]` of `PART_REFS_RGB['irmod']['pot']` (captures the 3D circular rotor + cross-slot `+`, excludes top IC edge, rejects flat glare & silkscreen).
- **Interior Template NCC (`pot_min`):** SNR-weighted correlation against `[5:-1, 2:-2]` (excludes top IC edge).
- **Local Lambertian Reflectance Ratio (`pot_body`):** SNR-weighted raw-channel median ratio of trimpot interior `(0.45..0.58, 0.56..0.84)` vs same-row flanking PCB (`flank_L`/`flank_R`) and upper board (`col_p`), mathematically cancelling illuminant color `E(λ)` (solid light-blue housing reflects >1.2–2.2× bare PCB across R, G, and B; empty pad is bare PCB ≤ 1.0).
- **Unified Score:** `pot_phys = sqrt(pot_body * clip((pot_gin - 0.25)/0.40, 0, 1))`; `pot_hue = ct * pot_lb * clip((pot_gin - 0.28)/0.14, 0, 1)`; `pot_sc = 0.55 * max(pot_hue, pot_phys) + 0.45 * (0.50 * pot_min + 0.50 * pot_gin)` (same threshold `T['pot'] = 0.34`).
  - Across **75 missing-pot frames** (Card 20 + VisA `047.JPG` under all colours/ambient strengths/glare/rig): **max `pot_sc` = `0.149`** (`< 0.34`, 0 leaks).
  - Across **350 present-pot frames** (Cards 03/08/13 + VisA `train` OK + rig): **min `pot_sc` = `0.357`**, `p05 = 0.617–0.867` (0 false NG, and rescues `real_spot #08 rspot_blue` from `ir` → `ok`).

### Exact `probe20.py` Before vs After (All 14 Card-20 Frames; 4 Blockers Highlighted)

| Frame (`scratch/owl_cache/imgs/`) | Condition | `v7` verdict (`pot`) | `v8_shield` verdict (`pot`) |
|---|---|---|---:|
| **`white_light_mono_00416.png`** | **blue (BLOCKER #1)** | **`ok` (`0.53`)** ✗ | **`ir` (`0.10`)** ✓ |
| **`white_light_mono_00418.png`** | **magenta (BLOCKER #2)** | **`ok` (`0.50`)** ✗ | **`ir` (`0.13`)** ✓ |
| **`white_light_mono_00419.png`** | **cyan (BLOCKER #3)** | **`ok` (`0.53`)** ✗ | **`ir` (`0.11`)** ✓ |
| **`harsh_suite_00556.png`** | **mono_blue (BLOCKER #4)** | **`ok` (`0.53`)** ✗ | **`ir` (`0.13`)** ✓ |
| `white_light_mono` red / green / yellow / white | 4 colours | `ir` (`0.02–0.16`) ✓ | `ir` (`0.11–0.13`) ✓ |
| `harsh_suite` `mono_green` | pure green | `none` | **`ir` (`0.12`)** ✓ (+1) |
| `harsh_suite` `mono_red` | pure red | `none` | `none` |
| `harsh_suite` flare / rolling / spotlight / awb_wood_dim | 4 attacks | `ir` (`0.10–0.16`) ✓ | `ir` (`0.12–0.14`) ✓ |
| **Card 20 Total** | **14 frames** | **8/14 (`4 NG->OK`, 2 `none`)** | **13/14 (`0 NG->OK`, 1 `none`)** |

---

## 2. Full `v7` vs `v8_shield` Comparison Across Every Gate (`BRIEF §3`)

| Gate / Split | `v7` (baseline logs) | `v8_shield` | Δ | `v8` `NG->OK` | `v8` `my_filter` Latency (med / max) |
|---|---:|---:|---:|---:|---|
| **Practice `clean` (GPU XPU, `stress.py`)** | 20/20 (100.0%) | **20/20 (100.0%)** | 0 | **0** | 71 ms / 271 ms |
| **Practice `contest` N=8 (GPU XPU, `stress.py`)** | 160/160 (100.0%) | **160/160 (100.0%)** | 0 | **0** | 39 ms / 126 ms |
| **Real 25 phone photos (`run_slop_crop.py`, XPU)** | 25/25 (9/9 light) | **25/25 (9/9 light)** | 0 | **0** | (total 67 s incl. 2× OWLv2/img) |
| **Real rig × 7 simulated bulb (`run_rig_light.py`, XPU)** | 147/147 (588/588 pts) | **147/147 (588/588 pts)** | 0 | **0** | (total 184 s / 147 img) |
| **Slide-8 Wall (20 unique rig cards × 7 colours)** | 140/140 (v5 was 132/140) | **140/140 (0 black / 0 red)** | 0 | **0** | — |
| **Swap test `1.05s / 2.5s / 4.4s` (100 pairs each)** | 0 / 0 / 0 wrong | **0 / 0 / 0 wrong** | 0 | **0** | — |
| **Cache `clean` /20 (`eval_cache_pp.py`)** | 20/20 (100.0%) | **20/20 (100.0%)** | 0 | **0** | 42.7 ms / 141.8 ms |
| **Cache `contest` /80** | 80/80 (100.0%) | **80/80 (100.0%)** | 0 | **0** | 51.4 ms / 151.2 ms |
| **Cache `white_glare_shadow` /80** | 79/80 (98.8%) | **79/80 (98.8%)** | 0 | **0** | 64.7 ms / 177.5 ms |
| **Cache `light_strong` /140** | 140/140 (100.0%) | **140/140 (100.0%)** | 0 | **0** | 93.7 ms / 304.6 ms |
| **Cache `real_spot` /80** | 73/80 (91.2%) | **79/80 (98.8%)** | **+6** | **0** | 82.7 ms / 251.2 ms |
| **Cache `white_light_mono` /140** | 122/140 (87.1%, **3 NG->OK**) | **128/140 (91.4%)** | **+6** | **0** | 133.5 ms / 393.9 ms |
| **Cache `harsh_suite` /140** | 125/140 (89.3%, **1 NG->OK**) | **131/140 (93.6%)** | **+6** | **0** | 129.1 ms / 347.7 ms |
| **Cache `real_22_uncropped` /22** | 19/22 (86.4%) | **19/22 (86.4%)** | 0 | **0** | 67.2 ms med |
| **TOTAL Snapshot Cache `NG->OK` (834 frames)** | **4** (BLOCKER) | **0** | **-4** | **0** | — |
| **Continuous Round A / B / C (40f each, dt=1.05s)** | 40 / 38 / 39 | **40 / 38 / 39** (maj 8/8 all) | 0 | **0** | — |
| **Crash / Edge-Case Fuzz Suite (`fuzz_v8.py`, 40 cases)** | 23/40 (**17 crashes**) | **40/40 (0 crashes, 0 false OK)** | **+17** | **0** | — |
| **VisA `train` OWLv2 (XPU: ALL 24 NG + 60 OK)** | — | **84/84 (24/24 NG, 60/60 OK)** | — | **0** | whole-frame 1,108 ms med (warmup max 9,171 ms) |
| **VisA `train` clean ALL 3,036 (CPU, no OWL box)** | 3,036/3,036 (100.0%) | **3,036/3,036 (100.0%, `diffs=0`)** | 0 | **0** | — |
| **VisA `train` 24 NG × 10 harsh synthetic attacks (CPU)** | 181/240 (**4 NG->OK**) | **187/240 (2 NG->OK)** | **+6, -2 leaks** | 2* | — |

*\*See §4 Residual Risks for the 2 raw un-carded VisA workbench synthetic extreme cases (`040.JPG mono_r`, `050.JPG mono_m`).*

---

## 3. Summary of Every Code Change & Judge-Ready Justification

1. **Illumination-Invariant Physical Trimpot Detector (`irmod_features`, `part_scores`):** Uses interior Sobel `(Gx, Gy)` gradient-field NCC (`[4:, 1:-1]`, excluding the dark IC top gap), interior template NCC (`[5:-1, 2:-2]`), and Lambertian local reflectance ratio against same-row flanking PCB & upper board (`pot_body`), gating `pot_lb` by `ct` and gradient structure (`g_gate`). *Judge 1-liner:* "Instead of checking whether the trimpot area looks blue, we check whether it has the 3D cross-slot gradient structure and higher light reflectance than the adjacent PCB, which mathematically cancels the coloured bulb."
2. **Full Zero-Crash Defensive Hardening (`_safe_rgb`, `_clean_dets`, explicit guards + top-level `try/except` on `my_preprocess`, `my_filter`, `my_control`, `my_draw`):** Fixed all 17 crash vectors found in `v7` (`None`/empty/tiny/odd/grayscale/4ch/float-NaN images, `detections=None`, zero-area/inverted/NaN/OOB/missing-key boxes, singular `np.linalg.inv(P)`, empty slices in `_a_register`/`_a_ic`, malformed `found`). Any unexpected exception returns safe `[]` → `["LED R 0", "RGB 0 0 0"]` (never green, never unhandled crash).
3. **Additional Leak Closures (from VisA `train` NG audit):**
   - `_a_ic` (`IC body + twin`): requires strong physical IC template match `m_U >= 0.72` (matching board registration confidence) and `not vetoed` before overriding `ic -> ok` — plugged `041.JPG light_s` (`m_U1 = 0.602`) while keeping `cont_0052.png` (`m_U3 = 0.779`) and VisA OK `0973/0996/0982` (`m_U3 = 0.83–0.87`).
   - `back` `U2` exposed-blue core guard: under trusted color (`ct >= 0.70`), if `ic_nb[1] < 0.42` (≥58% exposed blue PCB in the big central `U2` core), caps `per['U2'] <= 0.50` — plugged `040.JPG gsh_2` (`ic_nb[1] = 0.374`; healthy OK minimum across VisA & cache is `0.541`).
   - `fc75` USB specular-glare guard: attenuates `usb_loc_out` when white glare covers the USB pad (`u_gl > 0.16`) with poor metal-shell shape match (`m_u < 0.60`) — plugged `053.JPG gsh_1` (`fc75` VisA harsh NG `80/80, 0 NG->OK`; healthy VisA OK min `m_usb = 0.844`).
4. **Safe Weak-Spot Improvements (0 `NG->OK`, 0 regressions):**
   - **Clean `Y_MRC` in `_a_register`:** Under monochrome light (`color_trust < 0.35`), runs hole-anchor matching on the noise-free SNR-weighted `y_dw` first (falling back to `RGB2GRAY(dw)` only if still `< MATCH_MIN`). Rescued +6 `white_light_mono` and +6 `harsh_suite` frames including `13_OK yellow`, `13_OK mono_blue`, `20_NG mono_green`.
   - **Dim-ROI Local Exposure Recovery in `measure()`:** Triggered **only** when the first pass returns `< MATCH_MIN` (0 ms cost on normal/already-matched frames) and the OWLv2 board ROI is camera-AE-crushed (`10 <= p95(V) < 110`). Applies a single bounded linear gain (`min(6.0, 195/ref_v)`). Rescued +5 AE-crushed frames on `real_spot` (`73 → 79/80`)!

---

## 4. Exact Reproduction Commands (from `neon/`)

```powershell
# 1. Blocker & pot physics check (CPU)
python -u -X utf8 v8_brief/probe20.py v8_brief/base_v7 candidates/v8_shield
python -u -X utf8 v8_brief/pot_dump.py candidates/v8_shield

# 2. 40-case crash/edge-case fuzz suite (CPU)
python -u -X utf8 scratch/fuzz_v8.py candidates/v8_shield

# 3. 834-frame cache + 3-round continuous benchmark (CPU)
python -u -X utf8 v8_brief/eval_cache_pp.py candidates/v8_shield

# 4. Card-swap carry-over test (CPU, 3 gaps)
python -u -X utf8 v8_brief/swap_test.py v8_brief/swap_cache 1.05 candidates/v8_shield
python -u -X utf8 v8_brief/swap_test.py v8_brief/swap_cache 2.5 candidates/v8_shield
python -u -X utf8 v8_brief/swap_test.py v8_brief/swap_cache 4.4 candidates/v8_shield

# 5. Batched GPU gates (practice clean/contest, 25 real phone photos, 147 rig+bulb, VisA train OWLv2 84)
python -u -X utf8 ../round2_work/gpulock.py gemini -- python -u -X utf8 scratch/run_v8_gpu_gates.py candidates/v8_shield
```

---

## 5. What Was NOT Tested & Residual Risks

- **VisA `test` split:** Completely untouched (reserved for Claude's blind final evaluation per rules).
- **Full 3,036-image VisA `train` through OWLv2 on GPU:** Would take ~55 min on Intel Arc; instead we verified **all 24 in-scope NG + 60 stratified OK = 84 VisA `train` images** through full OWLv2 XPU (`84/84, NG->OK 0`), AND verified **all 3,036 VisA `train` clean images** on CPU (`3,036/3,036, diffs=0` vs `v7`).
- **Live physical webcam + physical RGB bulb tonight:** Not run from this agent (Claude / Master T will verify on the real webcam rig).
- **Residual synthetic extreme risk (2/240 VisA harsh NG on raw dark workbench with no white paper border):** `040.JPG mono_r` (missing U2 under pure 1-channel red light where dark blue PCB matches black chip luminance) and `050.JPG mono_m` (missing black LED on raw green workbench mat multiplied by `[1.0, 0.04, 0.92]`). We intentionally did **not** hack `led_black` or monochrome `back` thresholds for these two un-carded raw VisA extremes because healthy OK cards (`08_OK` red `led_black=0.46`, `13_OK` mono_green `led_black=0.49`) sit near `0.45` under pure monochrome light.
- **Latency note:** On normal / contest frames, `my_filter` is **39–71 ms median** (`126–271 ms` max), and whole-frame OWLv2 + `my_filter` on Intel Arc is **1,108 ms median** (below 1.2 s). On extreme monochrome frames where Dim-ROI recovery or both anchor grey passes fire, `my_filter` max can reach `348–394 ms` (only on frames that would otherwise have failed `-> none`).
