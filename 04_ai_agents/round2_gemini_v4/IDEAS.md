# Round 2 Finals — Phase A: Deep Forensic Analysis & 25 Concrete Techniques

*Gemini (team 091 อะไรนะ) · 11 Dec 2026*

---

## 0. Forensic Diagnosis of Baseline v3 (Before Changing a Single Line)

Inspecting `entry/script_body.py`, `../round2_official/pictures/print_A4.pdf`, `../round2_work/f_train_raw.csv` (3,036 VisA train boards), `../round2_work/f_practice.csv` (20 clean), and `../round2_work/f_practice_aug.csv` (160 `contest_view` views) plus visual inspection of every failing frame revealed **seven concrete root causes**:

| Root cause | Observed failure in baseline v3 | Impact |
|---|---|---|
| **RC1. Blind OWLv2 single-box clipping** | `find_board(img, best["box"])` clips the blue mask to top-1 OWLv2 box even when OWLv2 crops half the board; if `>= 0.2%` blue pixels remain, it never falls back. | **33 / 35** errors on clean VisA train (31 `irmod` + 2 `back`), all scoring `0.87–0.99` without the bad box! |
| **RC2. Cool color cast fools `blue_mask` + `p80` filter** | Under a cool webcam/print cast, the neutral gray photo mat crosses `S > 35, H ∈ [85,125]`. Because the gray mat is 3–5× larger than the PCB, `0.45 * p80(sat)` stays inside the gray mode → `find_board` boxes the whole gray photo (`match ≈ 0.14–0.31`). | **5 / 8** errors on `practice_aug` (`05a2, 05a3, 07a0, 12a5, 14a3`) |
| **RC3. Green mat / LED reflection leaks across `H >= 85` + `22px` dilation** | Royal-blue PCBs are `H ≈ 100–125`, while green/teal mat leaks across `H = 85`. A tiny reflection speck on the clear IR LED (`pcb3/0069, 0814, 0015`) or cool-shifted green mat (`08a7, 20a0`) is bridged into the PCB by `k = 0.035*640 = 22px` dilation, stretching the box off-target. | **2 / 8** errors on `practice_aug` (`08a7, 20a0`) + `pcb3/0069` on clean train |
| **RC4. `photo_region` false-triggers on PCB white silkscreen & fails on edge-clipped cards** | HC-SR04 has a continuous white silkscreen perimeter; `photo_region` mistakes it for a paper card (`pcb1/0724, 0819`, clipping left edge of PCB). Conversely, when a printed card corner touches the 640×480 border (`10a4`), `RETR_CCOMP` loses the closed white ring. | Degrades `front` clean OK (`match 0.71`), breaks on blue desks with partial cards |
| **RC5. Grille blur collapse & wide transducer template** | Under blur (`contest_view`), fine mesh `tex` drops from `9.6 → 2.1`; meanwhile `ZONES["front"]` includes the bright white housing ring, giving cap-removed NG (`06a5, 07, 045`) free NCC `0.45–0.51` (`06a5` false OK `0.492`). Also `bright > 1.25` penalizes OK grilles under dark/uneven light (`min = -1.44`). | Hardest part-level failure (`06a5` wrong; `07` margin only `0.03`) |
| **RC6. Narrow IC margin (`back`) & `chip()` collapse under faded prints** | `ZONES["back"]` includes bright flanking solder pads, giving missing-IC `pcb2/040` free NCC `0.70` (`score 0.728` vs worst OK `0.808` / aug `0.782`). Meanwhile `z.chip()` (`V < 0.85*vb`) drops from `0.126` to `0.002` under faded prints/glare. | Very tight OK/NG gap on `back` (`0.782` vs `0.728`) |
| **RC7. `fc75` `usb_out` hits white paper border + dark-metal HW-168/TC4056A variant** | On `fc75` (4:3 photo margin is only ~10% of board height!), `Zones.__init__`'s `bg` at `y ∈ [-0.25,-0.08]` lands on the **white paper border**, making `usb_out = 1.0` on every augmented NG board! And `pcb4/0423.JPG` (TC4056A/HW-168 dark metallic USB) fails `z.metal()` (`V > 0.9*vb`), scoring `0.479 < 0.58`. | `pcb4/0423` clean error + wasted protrusion cue |

---

## 1. Ranked Master List of 25 Concrete Techniques

Ranking key: **Priority** = expected impact on Code Score + Live Score ÷ implementation risk & latency.

### Tier 1 — Highest Impact, Low Risk (Test ALL in `big_shot.py`)

#### #1. Multi-Candidate Board Selection via Golden-Board Score (`cand_select`) — **[Code + Live]**
- **Fixes**: RC1 (33/35 clean train failures where OWLv2 gave a partial/bad box), plus blue-desk failures where full-image alone fails.
- **Why it works**: `find_board` currently commits blindly to `max(boards)` box. Instead, generate up to 3–4 candidate rectangles: (1) top-1 OWLv2 box inside `photo_region`, (2) top-2/3 distinct OWLv2 boxes (IoU < 0.5), (3) `photo_region` without box, (4) full image without box (fast-path: skip extra candidates if candidate #1 already achieves `match >= 0.75` and plausible aspect ratio!). Score each candidate with `which_board` (including aspect-ratio prior) and pick the highest match.
- **Measure**: Low-match rate (`match < 0.40`) and board-type accuracy on `train_raw`, `train_aug`, `practice_aug`, `harsh_aug`.
- **Risk**: Very low. Could pick a blue distractor ONLY if a distractor scores higher on a 4-type golden board template than the real PCB (essentially impossible with aspect-ratio prior).
- **Cost**: `0 ms` on easy frames (fast-path); `+2–4 ms` only when candidate #1 is weak.

#### #2. Color-Cast-Invariant Blue Excess + Otsu/High-Percentile Segmentation + Higher Hue Floor (`blue_seg_v2`) — **[Live + Code]**
- **Fixes**: RC2 (gray photo mat turning blue under cool casts) and RC3 (green mat leaking across `H = 85`).
- **Why it works**:
  1. Raise blue hue lower bound from `85` to `94` (royal blue PCBs lie at `H ∈ [100, 125]`; green/teal mat is `< 90`).
  2. Compute continuous **blue excess** `be = np.clip(B - np.maximum(R, G) * 0.85, 0, 255)` (or `B - 0.5*(R+G)` / CIELAB `128 - b*`) inside the candidate region. A cool color cast shifts gray mat from `be=0` to `be=12`, whereas the royal-blue PCB sits at `be=45–110`.
  3. Replace `0.45 * p80(S)` with bimodal separation: threshold `be` at `max(18, 0.50 * p97(be_in_mask))` (or Otsu on `be` restricted to blue-hue pixels, clamped below `0.65 * p98`). Because `p97` always lands on the PCB even when the gray mat is 80% of the mask, the gray mat is cleanly rejected!
- **Measure**: Localisation accuracy & `match < 0.40` rate on `practice_aug`, `train_aug`, and cool-cast `harsh_aug`.
- **Risk**: Low; check dim/washed-out prints (`be` could drop to `15–20`, so keep floor adaptive via `p97` and min floor `~10–12`).
- **Cost**: `< 1.5 ms`.

#### #3. Morphological Speckle Removal Before Bridging + Edge-Column Trim (`clean_mask`) — **[Code + Live]**
- **Fixes**: RC3 (`pcb3/0069, 0814, 0015`, `08a7, 20a0`) where a tiny blue reflection on the clear LED or green-mat speckle gets bridged into the PCB by `22×22` dilation, stretching `minAreaRect` by 15%.
- **Why it works**:
  1. Apply `MORPH_OPEN(3×3)` + drop tiny connected components (`area < max(15, 0.008 * max_comp_area)`) BEFORE dilating to bridge silkscreen/IC gaps.
  2. Use a tighter dilation kernel (`0.022 * sqrt(board_area)` or `0.024 * max_dim`, capped cleanly) so distant specks (`> 10 px` outside PCB) are never absorbed.
  3. After warping `upright`, trim any extreme left/right/top/bottom border columns where blue density is `< 8%` (e.g. a surviving LED speck sticking out past the straight PCB edge) and re-crop tightly!
- **Measure**: `irmod` `match` and `m_led_black` / `led_black` on `pcb3/0069, 0814, 0015` and `train_raw` / `train_aug`.
- **Risk**: Low; make sure `MORPH_OPEN` doesn't erase thin blue strips on tiny distant boards (`board < 120 px` → use `3×3` or skip open when `m.sum() < 400`).
- **Cost**: `< 1 ms`.

#### #4. Thick-Border White Card Detector + Paper-Border White Balance (`card_wb`) — **[Live + Code]**
- **Fixes**: RC4 (`photo_region` firing on PCB silkscreen in `pcb1/0724, 0819`, failing on edge-clipped cards in `10a4`), and removes webcam/printer/lighting color casts before segmentation & part checks!
- **Why it works**:
  1. **Silkscreen guard**: A real paper border is wide (`>= 4 px`) and encloses a photo margin (blue pixels cover `< 60%` of the hole, whereas inside HC-SR04 silkscreen blue+components fill `~95%` and the white ring is `1–2 px` thin). Requiring `MORPH_OPEN(5×5)` on `white` (or `blue_in_hole / hole_area < 0.65` AND white band thickness `>= 4 px`) completely eliminates silkscreen false triggers!
  2. **Edge-clipped card support**: If no closed white hole is found, check if padding the image boundary by 2px of `white=1` ONLY along edges where `white` already touches the border closes a valid photo hole (`area ∈ [8%, 85%]` of frame, containing a blue PCB).
  3. **Paper White Balance**: Whenever a valid paper card border is found, sample the median `[R, G, B]` of the white ring (`dilate(hole, 15) - dilate(hole, 3)` intersected with `white`). Apply clamped von Kries white balance `gain = clip(mean(wb)/wb, 0.72, 1.38)` to the photo region! On clean digital VisA/practice photos, no paper card exists → **100% untouched**; on printed cards under fluorescent/warm/cool webcams, color cast vanishes!
- **Measure**: `practice_aug` / `train_aug` / `harsh_aug` (extreme fluorescent/tungsten/blue cast) accuracy & `match` mean; verify zero regressions on `train_raw`.
- **Risk**: Medium if paper border is heavily shadowed on one side — mitigate by taking the **75th percentile** (brightest clean paper) of the ring and clamping per-channel gain ratio `max(gain)/min(gain) <= 1.45`.
- **Cost**: `~1.5 ms`.

#### #5. HC-SR04 Front (`grille`): Radial Moat-Contrast + Blur-Compensated Mesh + Tight Inner-Disc NCC (`grille_v2`) — **[Code + Live]**
- **Fixes**: RC5 — the hardest live defect (`06a5` false OK, `07` narrow margin, OK grilles penalized under uneven/dark light, blur killing `tex`).
- **Why it works**: Replace fragile `HoughCircles` + overly wide zone with **aligned radial transducer analysis** centered via fast local dark/rim centroid refinement inside `(0.13..0.31)` and `(0.69..0.87)`:
  1. **Blur-invariant Missing-Cap Signature (Moat Contrast)**: On EVERY cap-removed NG (`06, 07, 10, 040, 044, 045, 054, 055`), the exposed smooth bright cone (`r < 0.42 R`) is surrounded by a **pitch-black circular moat** (`0.52 R < r < 0.78 R`). Compute `moat_drop = (p80(center) - p15(moat)) / (local_rim_p95 - p5_board + 1)` and `moat_dark = p15(moat) / (p50(center) + 1)`. On an OK uniform mesh, center and outer mesh have nearly equal brightness → small `moat_drop`, high `moat_dark`! Survives **heavy Gaussian blur (`sigma=2.0`)**!
  2. **Missing-Transducer Signature (Flat White Pad)**: On `12, 18, 041, 043, 046`, the entire circle `r < 0.75 R` is flat bright white (`p50(inner) / local_vb > 1.35`, very low inner std, no dark rim). Normalizing against **local flat-field PCB brightness** prevents dark-PCB false NGs!
  3. **Tight Inner-Disc-Only NCC (`r < 0.65 R`)**: Mask out the outer white housing ring (`r > 0.68 R`) when matching the grille template so NG transducers don't get `0.48` free correlation from the intact housing!
  4. **Blur-Compensated Bandpass Mesh Energy**: Measure high-freq mesh texture (`Laplacian` / DoG in `r < 0.52 R`) divided by the **board's own reference edge sharpness** (95th-percentile gradient on the transducer outer rim / PCB edge). Blur reduces both numerator and denominator, stabilizing texture across focus distances!
- **Measure**: OK min / p1 vs NG max on `train_raw`, `train_aug`, `practice_aug`, and heavy-blur `harsh_aug`.
- **Risk**: Low-medium; must validate on all 753 clean + augmented OK grilles to ensure dark shadows on one transducer edge don't look like a moat (use **circularly-symmetric** annular median/p30 across 8 angular sectors — a real missing-cap moat is dark in **all 360°**, whereas a directional shadow is only dark on one side!).
- **Cost**: `~2 ms`.

#### #6. HC-SR04 Back (`ic`): Tight IC-Core Non-Blueness + Pin-to-Body Contrast (`ic_v2`) — **[Code + Live]**
- **Fixes**: RC6 — narrow `back` margin (`OK 0.782–0.808` vs `NG 0.728` on `pcb2/040`), `chip()` collapsing under faded prints.
- **Why it works**: Inspect the **strict inner epoxy core** of `U1`, `U2`, `U3` (strictly between the two solder-pad columns, with small ±3px alignment shift):
  1. **Core Blue-Exposure (`core_blue`)**: When an IC is missing, the **blue PCB solder mask** is exposed dead-center between the pads (`be_core / be_pcb ≈ 0.7–1.1`, `S_core / sb ≈ 0.7–1.1`). When present, the black plastic package covers it completely (`be_core / be_pcb ≈ 0.0`, `S_core / sb < 0.30`). Works even under faded ink, gamma, and glare!
  2. **Pin-to-Body Luminance Contrast (`pin_contrast`)**: Compare median V of the IC core against the flanking bright silver pin strips (`(V_pins - V_core) / (V_pins + 10)`). Immune to global brightness/exposure shifts!
  3. **Core-Weighted / Tight NCC**: Shrink the IC template zones tightly around each chip + pins (excluding surrounding resistors) so missing-IC footprints can't get `0.70` free NCC.
- **Measure**: OK p1 / min vs NG max on `pcb2` across `train_raw`, `train_aug`, `practice_aug`, `harsh_aug`.
- **Risk**: Very low; verify small alignment jitter (`±5%`) by sliding the core window to minimize blueness / maximize chip match within `±4 px` (or using fine board alignment #9!).
- **Cost**: `< 1 ms`.

#### #7. FC-75 / HW-168 (`usb`): Non-Blue Core Coverage + Local-Background Protrusion (`usb_v2`) — **[Code + Live]**
- **Fixes**: RC7 — `pcb4/0423.JPG` (TC4056A/HW-168 dark metallic USB failing `z.metal()`) AND `usb_out` hitting the white paper border on cards.
- **Why it works**:
  1. **Non-Blue USB Core (`usb_nonblue`)**: In `(0.00, 0.16, 0.34, 0.72)`, even a dark/shadowed/tarnished metal shell like `pcb4/0423` has **zero blue** (`be < 0.35 * be_pcb` and `S < 0.50 * sb`), whereas all missing-USB boards expose significant blue PCB between the pads.
  2. **Local-Background Protrusion (`local_usb_out`)**: Compare the left-protruding USB tongue `x ∈ [-0.08, -0.015], y ∈ [0.34, 0.70]` against **adjacent photo background strictly above & below it** `x ∈ [-0.08, -0.015], y ∈ [0.04, 0.20] ∪ [0.82, 0.96]`. Guaranteed never to touch the white paper border! Gives `0.6–0.95` on OK (including `0423` = `0.85`!) vs `~0.01` on NG!
  3. Combine `usb_nonblue` + `local_usb_out` + `m_usb` (with fallback tolerance for dark-metal shells when `local_usb_out` and `usb_nonblue` are strong).
- **Measure**: `pcb4/0423` + all 754 OK / 8 NG `train_raw`, `train_aug`, `practice_aug`.
- **Risk**: Very low; check if any `fc75` card is cropped so tightly on the left that `x = -0.08` leaves the photo (cap protrusion strip to `x ∈ [-0.06, -0.01]`, which is inside every VisA/practice photo).
- **Cost**: `< 0.5 ms`.

#### #8. IR Module (`irmod`): Joint Shape+Color `pot`, Local-Bg `led_black`, and Bent-LED-Tolerant `led_clear` (`irmod_v2`) — **[Code + Live]**
- **Fixes**: Unused `m_pot` signal, `led_black` sensitivity to dark/green/faded backgrounds, `led_clear` sensitivity to bent LEDs (`pcb3/0200`) and white desks, and `self.bg` hitting white card borders.
- **Why it works**:
  1. **Local LED Background (`local_led_bg`)**: Sample background from `x ∈ [1.03, 1.24], y ∈ [-0.22, -0.04]` and `[1.04, 1.22]` (filtering out any bright white paper border pixels `S < 35 & V > 180`!).
  2. **`pot`**: Fuse `light_blue()` (using flat-field local `V_pcb`), `m_pot` shape NCC, AND inner-vs-PCB brightness ratio (trimpot is always brighter sky-blue with a crisp cross-slot!).
  3. **`led_black`**: Fuse `dark` relative to `local_led_bg` (`V < 0.65 * V_bg`, not fixed `-25`!), **green-loss / color distance from `local_led_bg`**, and `m_led_black` with `±20%` search margin (tolerant to bent LEDs).
  4. **`led_clear`**: Fuse `m_led_clear` (`±20%` search), `not_bg` vs `local_led_bg`, and **edge/gradient energy** inside the clear dome (visible even on bright white desks where raw intensity matches background!).
- **Measure**: Separate OK vs NG per sub-part (`pot`, `led_black`, `led_clear`) on `train_raw`, `train_aug`, `practice_aug`, `harsh_aug`.
- **Risk**: Low; ensure the `±20%` search for `led_clear` cannot slide down onto `led_black` (clamp y-search strictly to `y <= 0.52` for clear and `y >= 0.48` for black!).
- **Cost**: `< 1 ms`.

#### #9. 2D Flat-Field PCB Illumination Normalization (`flatfield`) — **[Live + Code]**
- **Fixes**: Directional lighting gradients, lamp hotspots, and half-board shadows that break global `self.vb` comparisons across `front`, `back`, `irmod`, `fc75`.
- **Why it works**: Fit a 2D linear illumination plane `V_pcb(x, y) = a + b*x + c*y` (and `S_pcb(x, y)`) via 3-parameter least squares on all blue PCB pixels inside the canonical board (`np.linalg.lstsq`, 0.2 ms!). Normalize `V_rel = V / clamp(V_pcb(x,y), 30, 255)` for all part brightness tests (`grille` bright, `pot` light_blue, `ic` darkness, `usb` metal). On evenly lit images, `b ≈ c ≈ 0` (exact no-op); under half-board shadow, completely cancels lighting slope!
- **Measure**: Harsh shadow / uneven lighting benchmark + `practice_aug` / `train_aug`.
- **Risk**: Low; clamp predicted plane to `[0.5*vb, 1.8*vb]` so a localized glare spot can't tilt the plane wildly (use IRLS/median-trimmed fit, dropping top/bottom 10% V outliers!).
- **Cost**: `~0.4 ms`.

#### #10. Board Aspect-Ratio Prior + Fine Template Alignment Refinement (`ar_align`) — **[Code + Live]**
- **Fixes**: Wrong board-type switches (1.33 photo background matched as `back`), and ±3–6% `minAreaRect` alignment errors that misplace tight part zones (`U1, U2, U3`, `grille`, `usb`, `led`).
- **Why it works**:
  1. True board aspect ratios are tightly clustered: `fc75 = 1.30`, `front/back/irmod = 2.27` (`±2%` clean, `±15%` tilted). Add soft penalty `-1.0 * max(0, |log(ar / AR_t)| - 0.18)` to `which_board` scores.
  2. After selecting `(kind, flip)`, run fast 2D shift + scale refinement: match the `32×12` (or `48×18`) golden template over a padded canonical crop (`±8%` shift, scales `0.95, 1.00, 1.05`) using `cv2.matchTemplate` (`< 1 ms`), shifting `Zones` origin `(px, py)` and scale `(W, H)` to snap onto the golden board to within `±1–2 px`!
- **Measure**: Board type accuracy, mean `match`, and worst-case OK part NCC on `train_raw`, `train_aug`, `practice_aug`.
- **Risk**: Low; clamp max allowed shift to `±6%` so a missing part at one end (`usb` or `U1`) cannot pull the alignment off-center!
- **Cost**: `~1.5 ms`.

---

### Tier 2 — Strong Live & Code Enhancements (Test in `big_shot.py` or Phase C)

#### #11. Higher-Resolution Multi-Channel All-Train Median Golden Templates (`tmpl_v2`) — **[Code + Live]**
- **Fixes**: Noisy 60-board mean templates + binary `blue_mask` discontinuity in `signature()` (if a frame's blue mask flickers, half the template score drops!).
- **Why it works**: Build golden templates as the **median of 300+ VisA train OK boards** at `48×20` using **continuous blue-excess** (`B - 0.5*(R+G)`) + **luminance** (or **Sobel edge magnitude**) instead of hard-thresholded binary `blue_mask`. Continuous blue-excess has zero threshold cliffs!
- **Measure**: `which_board` margin (top-1 minus top-2 type score) and low-match rate across all benchmarks.
- **Risk**: Low; slightly longer template string in `script.py` (~6 KB total, well within editor limits).
- **Cost**: `~0.5 ms`.

#### #12. 4-Corner Perspective Dewarp (Card & PCB Homography) (`persp_dewarp`) — **[Live]**
- **Fixes**: Heavy webcam tilt (15–25° keystone distortion) where `minAreaRect` + `warpAffine` leaves trapezoidal skew inside `crop`.
- **Why it works**: When the white card's 4-corner quadrilateral is cleanly detected (`approxPolyDP` yields 4 vertices with convex area > 90% of hull), warp the card to an upright 4:3 rectangle (`640×480`) via `cv2.getPerspectiveTransform` BEFORE `find_board`! Also test direct 4-corner PCB quad fitting on the blue contour (`cv2.approxPolyDP` / extreme corner projection) when no card is seen.
- **Measure**: Accuracy under `contest_view` and heavy-tilt `harsh_aug` (tilt `2.5×` stronger than `aug.py`).
- **Risk**: Medium — noisy/rounded corners or hand overlapping a card corner can warp wildly if not strictly guarded (guard: 4-vertex polygon area within `±8%` of contour area, all interior angles in `60°..120°`, and keep affine rect as candidate in #1!).
- **Cost**: `~2 ms`.

#### #13. Veiling-Glare Black-Level & Contrast Recovery (`deglare`) — **[Live]**
- **Fixes**: Glossy printed paper under overhead lamps creating milky veiling glare (lifting black level from `15` to `65`, washing out dark ICs, black LEDs, and grille contrast).
- **Why it works**: Measure `p2` (darkest photo pixels, e.g., black shadow/pin/IC) and `p98` (paper white or bright silkscreen) inside the photo region. If black level is lifted (`p2 > 35` and `p98 - p2 < 190`), apply gentle linear black-level pull-down `(img - 0.6*p2) / (1 - 0.6*p2/255)`. Zero effect on clean photos (`p2 ≈ 10`).
- **Measure**: Glare subset of `harsh_aug` + `practice_aug`.
- **Risk**: Low if gated strictly on `p2 > 35` and soft factor `0.5–0.6`.
- **Cost**: `~0.8 ms`.

#### #14. Aligned All-Train Median Part Templates + Gradient-Magnitude NCC (`parts_v2`) — **[Code + Live]**
- **Fixes**: Slightly blurred 60-board mean part patches (`PARTS`); gray-only NCC sensitivity to shadows/gradients across a single part.
- **Why it works**: Rebuild `PARTS` using the **pixelwise median** of 200+ aligned VisA train OK boards (after #3 + #10 alignment!) so edges are crisp, AND test adding Sobel-magnitude NCC (or local z-normalized gray NCC inside tight part masks).
- **Measure**: Per-part NCC OK p1 vs NG max on `train_raw`, `train_aug`, `practice_aug`.
- **Risk**: Low.
- **Cost**: `~1 ms` (build time ~15s offline).

#### #15. Card-Crop + Light-Normalized `my_preprocess` for OWLv2 (`smart_preprocess`) — **[Live]**
- **Fixes**: OWLv2 struggling on distant/small printed cards (`irmod` on cluttered/blue desks) or dim lighting.
- **Why it works**: If our strict thick-border card detector (#4) finds a high-confidence card occupying `10%–75%` of the frame, return `(wb_card_crop, x0, y0)` to OWLv2 so OWLv2 inspects the zoomed-in board at full `960×960` resolution! (`my_filter` still receives the original full `image` with shifted boxes.)
- **Measure**: OWLv2 box IoU & recall on `practice_aug`, `train_aug`, and distant/cluttered `harsh_aug`.
- **Risk**: Medium — if card detector misfires on a non-card white region, OWLv2 won't see the board (mitigated by #1 full-image fallback in `my_filter`, plus strict card confidence check!).
- **Cost**: `~1 ms` (uses same card detector).

#### #16. Improved `prompts.txt` with Distractor Negatives (`prompts_v2`) — **[Live]**
- **Fixes**: OWLv2 boxing judge's hands, fingers, desk items, or paper borders instead of the circuit board.
- **Why it works**: Add negative prompts (`- a human hand`, `- fingers`, `- a desk`) and test sharper positive board queries (`a blue printed circuit board`, `an electronic sensor module`).
- **Measure**: Evaluate under `evaluate.py` + hand-in-frame `harsh_aug`.
- **Risk**: Low-medium — overly broad negatives (like `- a white paper`) could suppress a board sitting on paper if OWLv2 boxes the whole card! Must verify empirically before adopting.
- **Cost**: `0 ms` (OWLv2 encodes text once).

#### #17. Margin-Maximizing Calibrated Thresholds & Part Fusion (`calib_thresh`) — **[Code + Live]**
- **Fixes**: Sub-optimal hand-chosen weights (`+ 2*col`, `0.5*(a+b)`) and edge thresholds tuned only on clean data.
- **Why it works**: Jointly fit simple 2–3 feature linear/min combinations per part and set each threshold at the **max-margin midpoint** (or slight safety offset toward balanced OK/NG error) across `train_raw` + `train_aug` + `practice_aug` (strictly NO `test`!).
- **Measure**: Joint accuracy + minimum OK/NG separation margin across all 4 benchmarks.
- **Risk**: Low if kept to simple 2–3 physically meaningful features with clean rounded weights (no overfitting to 24 train NGs!).
- **Cost**: `0 ms`.

---

### Tier 3 — Live Continuous Mode, Temporal Stability & Demo Polish (Phase C)

#### #18. Confidence-Weighted Temporal Voting + Short Hold Hysteresis (`conf_vote`) — **[Live continuous]**
- **Fixes**: Flickering LEDs in continuous mode when one frame has motion blur, glare, or momentary hand occlusion (`history = []` currently drops lights immediately on a single blurry frame!).
- **Why it works**: Weight each frame's vote in the 5-frame window by `match * margin_conf`. If a single frame drops below `MATCH_MIN` (e.g., hand shadow passes across), hold the previous confident verdict for up to `0.8 s` (only 1–2 frames) before turning lights off — while immediately switching when a **different** board type or moved board (`Δpos > 40 px`) appears! Single-frame / snapshot mode (`history = []`) behaves identically.
- **Measure**: Simulated 10-frame video sequences with 1–2 corrupted frames (motion blur / glare spike / brief hand occlusion).
- **Risk**: Very low; keep hold timeout short (`0.8 s`) so removing a card turns lights off promptly.
- **Cost**: `~0 ms`.

#### #19. Canonical Multi-Frame Crop Averaging in Continuous Mode (`crop_avg`) — **[Live continuous]**
- **Fixes**: Webcam high-ISO sensor noise and JPEG compression artifacts on dim/distant boards.
- **Why it works**: When the board is stationary (`|Δcx|+|Δcy| < 15`, same `kind`/`flip`, `match >= 0.55`, within `1.0 s`), maintain a running EMA (`0.5 * prev + 0.5 * cur`) of the aligned `Zones` RGB crop! Boosts effective SNR and reduces single-frame noise jitter without delaying first-frame response. Reset immediately on board move/type change/snapshot mode (`len(history)==0`).
- **Measure**: Multi-frame noisy webcam simulation.
- **Risk**: Low-medium (could blur if judge slowly slides the card — guard tightly with `|Δcx|+|Δcy| < 10` AND `|Δangle| < 2°` AND `|Δscale| < 3%`).
- **Cost**: `~0.5 ms`.

#### #20. Blur & Size Diagnostic Feedback for Live Operator (`quality_hud`) — **[Live UX]**
- **Fixes**: Judge/teammate holding a card too far (`< 110 px`) or out-of-focus without realizing why `match` is low.
- **Why it works**: Compute `board_px` (long side of detected rect) and `sharpness` (Laplacian variance on board). Print clear diagnostic in Output and show subtle amber warning pill on `my_draw` (`"TOO FAR"`, `"BLURRY"`, `"GLARE"`) without blocking detection unless truly unmeasurable.
- **Measure**: Visual check on distant/blurry frames.
- **Risk**: Zero.
- **Cost**: `~0.3 ms`.

#### #21. Oriented AOI Inspection Overlay in `my_draw` (`aoi_draw`) — **[Demo + Presentation]**
- **Fixes**: Current `my_draw` only shows one axis-aligned box; judges can't see *what* the AOI actually inspected or *which* specific part is missing!
- **Why it works**: Project the oriented PCB boundary AND every inspected `ZONES` rectangle back to camera coordinates via inverse affine matrix `M_inv`. Draw:
  - Oriented PCB outline (green if OK, red if NG)
  - Per-part boxes: thin **green** on OK parts, bold **red/yellow** + label (`"U2 MISS"`, `"GRILLE R MISS"`, `"POT MISS"`, `"USB MISS"`) on missing parts!
  - Top-left compact HUD bar: board name, `OK / NG`, golden-board match %, and mini confidence bar.
- **Measure**: Visual inspection of rendered frames on all 20 practice + augmented frames; verify `< 2 ms`.
- **Risk**: Zero (never touches `my_control` or Arduino commands).
- **Cost**: `~1.5 ms`.

#### #22. Optional One-Shot `BUZZ` & Hardware Polish (`hw_polish`) — **[Demo]**
- **Fixes**: Adds unmistakable factory-line audio alert on NG during live judging (if allowed/desired).
- **Why it works**: Keep `BUZZ = False` by default (zero extra serial round-trip latency on Colab and 100% faithful to the required LED+RGB table), with a clean 1-line toggle `BUZZ_MS = 0` (set to `120` to beep once on NG transition) at the top of `script.py`. Also keep all tunable parameters (`MATCH_MIN`, `T`, `VOTE`) in a crisp, Thai-commented header block for 2-minute venue calibration.
- **Measure**: Verify `evaluate.py` `verdict()` stays 100% compatible.
- **Risk**: Zero when default off.
- **Cost**: `0 ms`.

#### #23. Symmetric Left/Right Consistency Bonus for HC-SR04 Front (`grille_sym`) — **[Code + Live]**
- **Fixes**: Single-sided missing grille (`06, 07, 10, 18, 040, 041, 046, 054, 055`) under extreme blur or lighting where absolute scores are borderline.
- **Why it works**: On an OK HC-SR04 front, left and right transducers are identical hardware (`L` and `R` inner-disc NCC with each other > `0.75`, intensity difference small). When **one** grille is missing, `L`-vs-`R` cross-correlation drops sharply and their intensity/moat difference spikes! Because both grilles can also be missing (`12, 043, 044, 045`), use symmetry ONLY as a **penalty** (`-w_sym * max(0, asym - tau)`), never as a pass criterion!
- **Measure**: Improvement on single-sided NG (`06, 07, 10, 040, 054, 055`) vs OK boards under heavy blur/uneven lighting.
- **Risk**: Low-medium under strong left-to-right lighting gradient — MUST pair with #9 (`flatfield`) so lighting gradients don't create false asymmetry!
- **Cost**: `< 0.5 ms`.

#### #24. Extreme-Case Safety & Crash-Proofing (`hardening`) — **[Live + Code]**
- **Fixes**: Edge-case crashes on blank desk, 1px crops, saturated white frames, all-black frames, `NaN`/`Inf`, or flipped aspect ratio edge cases.
- **Why it works**: Guard every `resize`, `percentile`, `lstsq`, `matchTemplate`, and `slice` against empty arrays, degenerate rects (`w < 10` or `h < 10`), and non-finite values. Verify on fuzz suite (all-black, all-white, pure noise, blue desk with no card, giant zoom-in).
- **Measure**: Fuzz test passes 100% with 0 exceptions and `< 50 ms` worst-case latency.
- **Risk**: Zero.
- **Cost**: `~0 ms`.

#### #25. Harsh Live Stress Simulator (`scratch/harsh_aug.py`) — **[Evaluation Methodology]**
- **Fixes**: `aug.contest_view` misses real venue hazards: specular glare spots, half-board hard shadows, blue/teal desks with edge-clipped cards, judge's fingers overlapping card corners, 22° perspective tilt, motion blur, and extreme fluorescent/tungsten color casts.
- **Why it works**: Building an honest, brutal live stress suite in `scratch/harsh_aug.py` (tested on practice + train, NEVER test!) ensures our winning ideas genuinely survive tomorrow's real webcam and aren't overfit to `aug.py`'s exact parameters.
- **Measure**: Pass rate across all 8 hazard categories separately (gives diagnostic breakdown per hazard!).
- **Risk**: Zero (offline test tool only).
- **Cost**: Offline only.

---

## 2. Execution Plan (Phase B → Phase C)

1. **Build `scratch/harsh_aug.py`** (8 venue hazards on practice boards) and **cache OWLv2 boxes once** under a **single short GPU lock** for:
   - `practice` clean (20 images)
   - `practice` `contest_view` N=8, seed=7 (160 images — exact `evaluate.py` seed!)
   - `practice` `harsh_aug` N=6 (120 images covering glare, shadow, blue desk + edge-clip, hand, heavy tilt, heavy blur, extreme WB cast, distant/dim)
   - `train` clean (3,036 images — or reuse cached boxes!)
   - `train` `contest_view` N=1, seed=7 (3,036 images — exact `evaluate.py` seed!)
2. **Run `scratch/big_shot.py`** completely on **CPU** against the cached OWLv2 boxes + images, toggling our top **12 switchable techniques** individually (ablation vs baseline v3) AND in combinations, printing a full comparison table across all 5 benchmarks + runtime in ms/frame!
3. **Follow the winners (Phase C)**: Assemble clean, self-contained candidates in `candidates/<name>/` (`prompts.txt` + `script.py` + `README.md`), also test `my_preprocess` and `prompts_v2` live through OWLv2, and validate final top candidates end-to-end via `python ../round2_work/evaluate.py` under GPU lock (strictly on `practice` and `train`, NEVER `test`).
4. **Deliver `REPORT.md`** before 22:30 with complete tables, honest failure analysis, and clear adoption recommendations.
