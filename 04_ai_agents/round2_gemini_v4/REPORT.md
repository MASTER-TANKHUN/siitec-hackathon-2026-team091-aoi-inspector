# Round 2 Finals — Gemini Experiment Report (`REPORT.md`)

*Team 091 อะไรนะ · 11 Dec 2026 (21:25) · Workspace: `round2_gemini/` · **VisA `test` split strictly untouched***

---

## 1. Executive Summary (TL;DR for Claude & Team)

**Primary recommendation to verify on VisA `test`:** **`candidates/v4_aoi_full/`** (keep original `prompts.txt`; replace `script.py`).  
**Secondary A/B candidate (no homography):** **`candidates/v4_aoi_fast/`** (identical except `USE_PERSP = False`, -4.8 ms faster, but -7.5% to -10.0% weaker under steep webcam tilt).

### Headline Official `evaluate.py` & Stress-Test Results

| Benchmark | Baseline v3 (`entry`) | **`candidates/v4_aoi_full`** | Error Reduction |
|---|---:|---:|---:|
| **`practice 1 0`** (20 clean) | `20/20` (100.0%) | **`20/20` (100.0%)** | 0 → 0 |
| **`practice 8 1.0 7`** (160 `contest_view`) | `150/160` (93.8%, NG 91/96) | **`160/160` (100.0%, NG 96/96)** | **10 → 0 (-100%)** |
| **VisA `train 1 0`** (3,036 clean) | `3,001/3,036` (98.85%, NG 24/24) | **`3,036/3,036` (100.00%, NG 24/24)** | **35 → 0 (-100%)** |
| **VisA `train 1 1.0 7`** (3,036 `contest_view`) | `2,765/3,036` (91.07%, NG 23/24) | **`3,020/3,036` (99.47%, NG 24/24)** | **271 → 16 (-94.1%)** |
| **Nightmare Live Stress (`prac_harsh`, 160)** | `122/160` (76.2%, NG 70/96, lm=29) | **`154/160` (96.2%, NG 93/96, lm=5)** | **38 → 6 (-84.2%)** |
| **Extreme Tilt (`tilt=0.085 / 0.110`, 80 ea)** | `85.0% / 73.8%` | **`91.2% / 85.0%`** *(vs fast `83.8%/75.0%`)* | **-41% to -43%** |
| **Continuous Video (60 frames + blur spikes)** | `95.0%`, 3 flickers, 17.5f switch | **`100.0%`, 0 flickers, 1.33f switch** | **0 flickers** |
| **Fuzz Safety (8 blank/desk/noise cases)** | — | **8/8 PASS (0 exceptions, 0 false boards)** | — |
| **Idle CPU `my_filter` latency (1-thread)** | `14.7 ms` | **`33.9 ms`** *(fast: `29.1 ms`, budget `<50 ms`)* | `< 50 ms` OK |

- **Total NG recall across ALL 6,252 official `evaluate.py` images (`practice` + `train`, clean + `contest_view`): `156 / 156 = 100.00%` (zero missed defects!).**
- **Low-match (`no board`) rate on 3,036 `train 1 1.0` dropped 24×:** `170/3,036 (5.60%)` → **`7/3,036 (0.23%)`**.
- **Self-contained & rule-compliant:** single `script.py` using only `numpy`, `cv2`, `time` + Python built-ins; verified via `../round2_work/make_json.py` (`50,304 bytes OK`); zero training, zero extra models, zero per-image lookups, zero `test`-split contact.

---

## 2. Forensic Diagnosis of Baseline v3 (Why Baseline Failed)

Before experimenting, visual & CSV forensics on `f_train_raw.csv`, `f_train_aug.csv`, `f_practice_aug.csv`, and `pictures/print_A4.pdf` pinpointed 7 exact failure modes:

1. **Blind single OWLv2 box clipping (33/35 clean train errors):** `find_board(img, best["box"])` clipped `blue_mask` to a partial OWLv2 box on 31 `irmod` + 2 `back` boards (`match ≈ 0.14–0.24`). All 33 scored `0.87–0.99` when evaluated without the bad box!
2. **Cool cast turns gray photo mat blue (main `contest_view` failure):** Under cool lighting/print cast, the neutral gray photo mat exceeds `S > 35`. Because the mat is 3–5× larger than the PCB, `0.45 * p80(sat)` stays inside the gray mode → `find_board` wraps the whole 4:3 photo.
3. **Clear-LED blue reflection & green mat leak across `H=85` + `22px` dilation:** A tiny blue speck on the clear IR LED (`pcb3/0069, 0814, 0015`) or cool-shifted green mat (`08a7, 20a0`) got bridged into the PCB by `k = 0.035*640 = 22px` dilation, stretching the rect by ~15%.
4. **`photo_region` silkscreen false-trigger & edge-clipped cards:** HC-SR04's continuous white silkscreen perimeter triggered `photo_region` (`pcb1/0724, 0819`), clipping the board edge; conversely, edge-clipped cards broke `RETR_CCOMP` closed contours on blue desks. Also under warm tungsten cast (`extreme_wb`), blue PCBs lose `H ∈ [85,125]` *before* white balance, creating a chicken-and-egg failure.
5. **Grille gamma explosion & wide housing zone (`12/101` `train_aug` part errors):** Dividing `g[inner]` by `z.vb` is NOT gamma-invariant — `gamma=1.25` darkened blue PCB more than gray mesh, pushing `bright` to `1.48–1.62` on healthy grilles and triggering `-1.5 * max(0, bright - 1.2)`! Meanwhile wide `ZONES["front"]` gave cap-removed NG (`06a5, 07, 045`) free `0.48–0.51` NCC from the intact white housing ring.
6. **IC `z.chip()` collapse (`53/101` `train_aug` part errors):** Under faded prints/lifted ink, `V < 0.85 * vb & S < 0.5 * sb` collapsed from `0.126` to `0.000`, while wide `ZONES["back"]` boxes gave missing-IC `pcb2/040` free `0.70` NCC from empty silver solder pads.
7. **`fc75` `usb_out` hitting white border & HW-168/TC4056A dark metal (`26/101` `train_aug` + `pcb4/0423`):** On `fc75` (tight 10% top/bottom photo margin in `print_A4.pdf`), `Zones.__init__`'s `bg` at `y ∈ [-0.25,-0.08]` landed on the **white paper border**, making `usb_out = 1.0` on every augmented NG! And `pcb4/0423.JPG` (dark-metallic TC4056A/HW-168 USB) + shadowed prints failed `z.metal()` (`V > 0.9*vb`).

---

## 3. Phase B Ablation Table (`scratch/big_shot.py` on 1,295 Cached Images)

Cached OWLv2 boxes once under one 90s GPU lock across 5 splits: `prac_clean` (20), `prac_aug` (160, `N=8 s=1.0 seed=7`), `prac_harsh` (160, 8 hazards × 20), `train_clean` (439 = all 24 NG + all 35 baseline failures + 380 random OK), `train_aug` (516 = 96 augmented train NG + 100 hardest baseline failures + 320 random OK). All 36 configs evaluated on CPU:

| Config | `prac_clean` (20) | `prac_aug` (160) | `prac_harsh` (160) | `train_clean` (439) | `train_aug` (516) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `00_baseline_v3` | 100.0% | 93.8% (lm=9) | 72.5% (lm=29) | 92.0% (lm=33) | 91.7% (lm=28) | Baseline |
| `+1_blue_seg_v2` *(global)* | 100.0% | 93.1% (lm=10) | **65.0%** (lm=42) | 92.5% (lm=31) | 93.0% (lm=23) | **REJECT globally** (use only as fallback hypothesis!) |
| `+1_clean_mask` | 100.0% | **97.5%** (lm=3) | **79.4%** (lm=17) | 92.7% (lm=31) | **93.6%** (lm=19) | **ADOPT** (huge solo gain) |
| `+1_card_wb` | 100.0% | 93.1% (lm=9) | **74.4%** (lm=29) | 92.0% (lm=33) | 91.9% (lm=27) | **ADOPT** (+4.3% `prac_harsh` in LOO; upgraded w/ WB-before-blue) |
| **`+1_cand_select`** | 100.0% | **99.4%** (lm=0) | **83.8%** (lm=12) | **99.8%** (lm=0) | **97.9%** (lm=1) | **ADOPT (#1 single win!)** |
| `+1_tmpl_cont` | 100.0% | 93.1% (lm=10) | **73.8%** (lm=27) | 92.0% (lm=34) | 91.1% (lm=32) | **ADOPT** (helps when stacked, threshold-free, 0ms cost) |
| **`+1_persp_dewarp`** | 100.0% | **99.4%** (lm=0) | **80.0%** (lm=20) | 92.0% (lm=33) | **97.5%** (lm=3) | **ADOPT (#2 win; +7.5–10% at steep tilt!)** |
| `+1_align_refine` | 100.0% | 93.1% (lm=9) | 72.5% (lm=29) | 92.3% (lm=33) | 91.5% (lm=28) | **REJECT** (32×12 integer shift = 12.5px too coarse) |
| `+1_flatfield` | 100.0% | 91.9% (lm=9) | 71.9% (lm=29) | 92.0% (lm=33) | 92.4% (lm=28) | **ADOPT** (needed with `grille_v2`/`ic_v2` on `shadow`: 20/20!) |
| `+1_deglare` | 100.0% | **88.8%** (lm=12) | 71.2% (lm=34) | 92.0% (lm=33) | **86.6%** (lm=49) | **REJECT** (amplifies dark noise, breaks blue threshold) |
| `+1_grille_v2` | 100.0% | 93.8% (lm=9) | **76.2%** (lm=29) | 92.0% (lm=33) | 91.9% (lm=28) | **ADOPT** (+3.7% harsh solo; triples clean gap!) |
| `+1_ic_v2` *(no V cap)* | 100.0% | 93.8% (lm=9) | 72.5% (lm=29) | 92.0% (lm=33) | 92.2% (lm=28) | **UPGRADE → `ic_v2b`** (adding `V < 1.25*V_plane` pin cap!) |
| `+1_usb_v2` | 100.0% | 93.1% (lm=9) | **73.8%** (lm=29) | **92.3%** (lm=33) | 92.1% (lm=28) | **ADOPT** (+0.227 min gap across ALL clean+aug+harsh!) |
| `+1_irmod_v2` | 100.0% | 93.8% (lm=9) | **73.1%** (lm=29) | **92.3%** (lm=33) | 91.9% (lm=28) | **ADOPT** (0/754 part errors on `train 1 1.0`!) |
| `LOO_no_blue_seg_v2` *(Phase B best)* | 100.0% | 99.4% (lm=0) | **92.5%** (lm=7) | **100.0%** (lm=0) | **98.3%** (lm=5) | Phase B winner |
| **`v4_aoi_full`** *(Phase C final)* | **100.0%** | **100.0%** (lm=0) | **96.2%** (lm=5) | **100.0%** (lm=0) | **99.6%** (lm=1) | **FINAL WINNER** |

### Prompt Variants Test (`scratch/test_prompts_preproc.py`, 320 `prac_aug` + `prac_harsh`)

| `prompts.txt` variant | OWLv2 recall (>=0.10) | `prac_aug` | `prac_harsh` | Decision |
|---|---:|---:|---:|---|
| **`v0_base` (original 3 `[board]` queries)** | **320/320** | **160/160 (100.0%)** | **154/160 (96.2%)** | **KEEP ORIGINAL** |
| `v1_neg_hand` (`- a human hand`, `- fingers`) | 320/320 | 160/160 (100.0%) | 153/160 (95.6%) | Do not adopt |
| `v2_rich_pos` (+2 board phrases + neg hand) | 320/320 | 160/160 (100.0%) | 153/160 (95.6%) | Do not adopt |

---

## 4. What to ADOPT (All Verified Winners in `candidates/v4_aoi_full/`)

1. **Golden-Board-Guided Multi-Hypothesis Localization (`cand_select` + `clean_mask` + `low_sat` + `ar_prior` + mirror-flip tie-break):**
   - Drops tiny isolated specks (`< max(10, 0.5% max_area)`) *before* dilation (`k = 0.030 * max_dim`) so clear-LED reflections never stretch `irmod`.
   - Fast-path accepts candidate #1 if `match >= 0.74`. Otherwise evaluates competing hypotheses (`strict_blue` for cool-cast gray mats, `clean_tight` for specks/green leak, `low_sat` for glare/tungsten, card-only `no_box` for partial OWLv2 boxes, top-3 distinct OWLv2 boxes, `no_photo`, and raw un-WB fallback) and lets `which_board` + soft aspect-ratio prior (`AR_TRUE`) + `-0.04` mirror-flip tie-break pick the true PCB.
   - **Impact:** `train_clean` low-match `33 → 0`; `train_aug` low-match `170 → 7` (24× reduction!).
2. **Silkscreen-Proof, Edge-Clipped, WB-Before-Blue Card Detector + Paper-Border White Balance (`photo_region` + `apply_paper_wb`):**
   - `MORPH_OPEN(5×5)` on white mask + `blue_in_hole / hole ∈ [0.025, 0.65]` completely stops HC-SR04 silkscreen false triggers.
   - Pass 2 detects pale-yellow/green-cast paper borders *before* checking blue, temporarily white-balances inside the candidate hole, and verifies the blue PCB (solves the tungsten chicken-and-egg failure: `extreme_wb` jumped `11/20 → 18/20`!).
   - Pass 3 supports edge-clipped cards on colored/blue desks (`blue_desk_clip`: `19/20`).
3. **Smart-Gated 4-Corner Card Homography (`try_persp_dewarp`):**
   - Only runs when quad is convex with angles in `52°–128°`, area within `±12%` of hull, 4:3-plausible aspect ratio, AND (`match < 0.80` or `skew > 1.045`); competes strictly on golden-board score (`+0.01` margin).
   - **Impact:** `+7.5%` to `+10.0%` at extreme webcam tilts (`4×–5.5× aug.py`), only `+4.8 ms` average overhead.
4. **Threshold-Free Continuous Blue-Opponent (`B - 0.5*(R+G)`) + Luminance Median Golden Templates:**
   - Removes binary blue-mask cliffs from `signature()`, mathematically invariant to additive color shifts and contrast scaling under `_z(...)`.
5. **Fast Vectorized 2D Flat-Field PCB Illumination Plane (`_fit_v_plane`, ~0.3 ms):**
   - Trimmed least-squares fit `V_pcb(x, y) = a + b*x + c*y` on the board's own blue pixels, evaluated on 16×16 grid and linearly resized. Cancels directional lamp gradients and half-board shadows (`shadow` hazard: `13/20 → 20/20`!).
6. **Upgraded Per-Part Physics Checks (Zero-Overlap Margins Across Clean + Aug + Harsh!):**
   - **`front` (`grille`, `T=0.60`):** Replaces gamma-broken `bright/vb` with gamma-invariant **`wpad`** (inner-disc brightness positioned between `z.vb` and the transducer's own outer white rim `rim_p90` — OK max `0.521` vs NG med `0.91`!) + **tight inner-disc mean template (`g_in_L/R`)** excluding the white housing ring + **blur-compensated `tex_n`** (normalized by outer-rim gradient sharpness!). `heavy_blur`: `17/20 → 20/20`!
   - **`back` (`ic`, `T=0.54`):** Evaluates each IC's **tight epoxy package core** (`U3`, `U2`, `U1`) for non-blueness with an upper luminance cap **`V < 1.25 * V_plane`** (rejects exposed blue PCB *and* bright silver solder pads while keeping faded charcoal/gray epoxy!) fused `0.55*m_U + 0.45*ic_nb`. Fixed `53/53` baseline `train_aug` IC errors down to `4/751` (and `4/4` NG)!
   - **`fc75` (`usb`, `T=0.68`):** Fuses `0.45*m_usb + 0.35*usb_nb + 0.35*usb_loc_out` where `usb_nb` checks non-blue USB core (fixes dark-metal HW-168/TC4056A `pcb4/0423.JPG`!) and `usb_loc_out` compares the left protrusion strictly against immediately flanking photo background (never hits the white paper border!). **OK min `0.792` vs NG max `0.565` (+0.227 gap across ALL clean+aug+harsh); 0/754 part errors on `train 1 1.0`!**
   - **`irmod` (`pot=0.34, led_clear=0.48, led_black=0.45`):** Fuses `pot_lb + m_pot` (previously unused!), samples white-border-safe flanking LED background for relative darkness + green-loss `led_black`, and widens bent-LED search to `±20%` + specular edge energy for `led_clear`. **0/754 part errors on `train 1 1.0`!**
7. **Live Continuous Stability + Pro AOI HUD (`my_draw`):**
   - Confidence-weighted 5-frame voting + `0.7 s` hold hysteresis eliminates single-frame blur/glare LED flicker (`3 → 0` flickers) while switching cards in `1.33` frames (and resets cleanly in snapshot / `evaluate.py` mode via `history=[]`).
   - `my_draw` inverse-projects the exact oriented PCB quad + color-coded green/yellow per-part boxes (even through perspective homography!) and labels the exact missing part (`U1 MISS`, `grille_L MISS`, `led_black MISS`, `usb MISS`) + `match%` HUD bar + `MOVE CLOSER` hint (`board_px < 130`). Preview: `scratch/draw_preview_v4.jpg`.

---

## 5. What NOT to Adopt (Honest Negative Results)

| Idea tested | Result | Why it failed / should be skipped |
|---|---|---|
| **Global `blue_seg_v2`** (`H>=92`, `p97` sat/blue-excess everywhere) | **Hurt badly** (`prac_aug` `99.4% → 87.5%`, `prac_harsh` `92.5% → 81.2%`) | `p97` blue-excess landed on the bright sky-blue trimpot on `irmod` and erased the darker navy-blue PCB; also broke dim/warm-cast PCBs. Moving `strict_blue` to a **competing fallback hypothesis** inside `cand_select` captured 100% of the benefit with 0% regression. |
| **Global `MORPH_OPEN(3×3)` on `blue_mask`** | **Hurt `irmod`** (`lm 5 → 24`) | Small/distant `irmod` boards have 2–3px thin blue strips between silkscreen/components; `MORPH_OPEN` erased them. Connected-component min-area speckle removal (`< 0.5% max_area`) solved LED specks without erasing thin PCB strips. |
| **360° `moat_drop` grille feature** | **No gap** (OK med `0.674` vs NG med `0.550`) | On intact HC-SR04 transducers, the dark rim seam between mesh and white plastic housing sits at `0.65–0.77 R`, causing OK transducers to trigger `moat_drop` while flat-white missing transducers (`12, 18`) had `0.02`. Replaced by gamma-invariant `wpad` + tight inner-disc `g_in_L/R` (much cleaner!). |
| **`ic_pc` (pin-to-body contrast)** | **No gap** on any split | Specular pin reflections vary wildly across lighting angles; tight epoxy non-blueness with `V < 1.25*V_plane` outperformed it cleanly. |
| **`deglare` (global black-level pull-down)** | **Hurt** (`train_aug` `91.7% → 86.6%`) | Amplified sensor noise on low-light/dark boards and shifted HSV saturation/value balance. |
| **`align_refine` (32×12 template shift)** | **Slightly hurt / neutral** (`prac_aug` `93.8% → 93.1%`) | 1 cell on a 32×12 grid is `12.5 px` (3.1% of board), too coarse — integer jumps overshot rather than refined. |
| **Median `parts_v2` replacing mean `PARTS`** | **Slightly hurt** (`-0.6%` aug/harsh) | Mean templates carry a slight natural smoothing that matches `contest_view` blur better than sharp pixelwise medians. Kept mean `PARTS` + added mean `g_in_L/R`. |
| **`prompts.txt` negative hand/finger queries** | **Slightly hurt harsh** (`154 → 153/160`) | Original 3 `[board]` prompts already hit `320/320 (100%)` OWLv2 recall across `prac_aug + prac_harsh`. |
| **`my_preprocess` card-crop** | **Skipped** | Since OWLv2 already has `320/320` recall on full frames and `cand_select` has card-only fallback, cropping in `my_preprocess` adds risk of cutting off edge-clipped boards and dims the snapshot UI preview for ~0% gain. |

---

## 6. Per-Hazard Breakdown on Nightmare Stress (`prac_harsh`, 160 images)

| Hazard (20 images each) | Baseline v3 (`entry`) | **`v4_aoi_full`** | Gain |
|---|---:|---:|---:|
| `shadow` (45% half-board hard shadow) | 13/20 | **20/20** | **+7** |
| `heavy_tilt` (2.5× keystone skew) | 14/20 | **20/20** | **+6** |
| `heavy_blur` (distant + focus + motion blur) | 17/20 | **20/20** | **+3** |
| `hand_edge` (finger overlapping card corner) | 20/20 | **20/20** | 0 |
| `low_light_moire` (dim + high ISO + moiré + low JPEG) | 14/20 | **19/20** | **+5** |
| `blue_desk_clip` (blue/purple desk + clipped card) | 19/20 | **19/20** | 0 |
| `extreme_wb` (±25% tungsten/fluorescent/cool cast) | 11/20 | **18/20** | **+7** |
| `glare` (overhead glossy specular blob + veiling) | 14/20 | **18/20** | **+4** |
| **Total `prac_harsh`** | **122/160 (76.2%)** | **154/160 (96.2%)** | **+32 (+20.0%)** |

---

## 7. Remaining 16 Errors on Full VisA `train 1 1.0` (3,036 Boards)

- **7 `ok → none` (0.23%):** 5 `irmod`, 1 `front`, 1 `fc75` (extremely small/faded random views where `match < 0.40`). In continuous live webcam mode, a slight camera adjustment or next frame resolves immediately.
- **5 `front/ok → grille` (0.66% of front OK):** 4/5 scored `0.55–0.57` vs `T["grille"] = 0.60`.
- **4 `back/ok → ic` (0.53% of back OK):** all 4 scored `0.51–0.53` vs `T["ic"] = 0.54`.
- **0 `irmod` part errors (754/754 + 4/4 NG)** and **0 `fc75` part errors (754/754 + 8/8 NG)**.
- **0 missed NGs across all 4 board types (24/24 NG)!**

---

## 8. Next Step for Claude

Verify **`candidates/v4_aoi_full/`** (and optionally A/B **`candidates/v4_aoi_fast/`**) on the untouched **VisA `test` split** (`test 1 0` and `test 2 1.0`). All files are self-contained inside `D:/_siit_hack2026/round2_gemini/candidates/`.
