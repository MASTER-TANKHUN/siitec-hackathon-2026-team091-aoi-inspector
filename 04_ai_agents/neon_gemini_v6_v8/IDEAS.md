# Phase A Research & Technique Catalog (`IDEAS.md`)

**Team 091 อะไรนะ · SIITec Hackathon 2569 Finals (Sat 12 Dec 2026) · Workspace: `final_kit_2/neon/`**

---

## 0. Physical Root-Cause Diagnosis of Current Baseline (`v5 = entry/`)

Before proposing fixes, we analyzed `entry/script.py`, `tools/fx.py`, `scratch/sample_check.jpg`, and the observed failure modes from `results.jsonl` and `GEMINI.md`:

1. **Why `light_fix` (global top-3% white patch) breaks under real RGB light attack:**
   - *Spatial non-uniformity:* A bulb next to the camera creates a spatially varying illumination field $E(x,y,c) = E_{\text{amb}} + (1 - E_{\text{amb}})\,\text{fall}(x,y)\,C_{\text{bulb}}(c)$. A single global gain from the brightest 3% over-corrects the far side and under-corrects/clips the near side.
   - *Flare & glare hijacking:* If the bulb orb or a clipped specular reflection `[255,255,255]` enters the top 3%, `ref.max()/ref.min() -> 1.0 < CAST_MIN`, silently disabling `light_fix`.
   - *Inverse-problem noise explosion (0–5% ambient pure LED):* Dividing a dead channel ($E_c \approx 0.02$) by `E_c` (even capped at `6×`) amplifies 8-bit quantization and JPEG block noise by `6×–36×`, creating bogus blue blotches that fool `blue_mask` **AND** creating high-frequency grain on smooth missing grilles — directly causing `grille -> OK` (`NG -> OK`) under `light_strong`!
2. **Why localization & matching collapse when blue disappears:**
   - `photo_region()` verifies card holes strictly via `blue_in_hole > 0.025`; under pure red/green/yellow LEDs it returns `None`, losing both paper-border WB and perspective dewarp.
   - `find_board()` relies 100% on `blue_mask(hsv)`; with zero blue signal, localization fails (`measure_none` / `match_low`).
   - `which_board()` weights `0.5 * gray_corr + 0.5 * blue_opponent_corr` equally even when the blue-opponent channel is pure amplified noise, dragging `match` below `MATCH_MIN = 0.40`.
3. **Why specular glare causes `NG -> OK` on `fc75` USB and `irmod` IR LED (and 58 false alarms on OK boards):**
   - `usb = 0.45*m_usb + 0.35*usb_nb + 0.35*usb_loc_out`: A smooth white glare blob covering an empty USB spot makes `usb_nb -> 1.0` (washes out blue) and `usb_loc_out -> 1.0` (brighter than flanking dark mat) → `0.70 > T["usb"] (0.68)` **even with zero USB shape (`m_usb = 0`)!**
   - `led_clear = max(m_clr, 0.6*clr_dist + 0.3*min(1, clr_edge))`: Smooth glare pushes `clr_dist -> 1.0` → `0.60 > T["led_clear"] (0.48)` **even with zero edges (`clr_edge = 0`) and zero shape (`m_clr = 0`)!**
   - On OK boards, additive veiling glare $I' = (1-g)I + g$ raises `wpad` (triggering `-2.2*(wpad-0.54)` on intact grilles) and pushes IC epoxy above `1.25 * V_plane` (killing `ic_nb`).
4. **Why v5's temporal hysteresis fails on Intel Arc (`~1.0 s/frame`) in continuous mode:**
   - `HOLD_SEC = 0.7` is **shorter than 1 frame (~1.0 s)** on Intel Arc, so `_last_good` never bridges even a single bad colored frame! And `now - x[0] < 2.0` retains only 1–2 frames instead of `VOTE = 5`.
5. **Why `my_filter` jumped from 35 ms to 120 ms (max 560 ms) under `light_strong`:**
   - When candidate #1 scores `< 0.74`, `measure()` executes up to 14 `find_board()` calls, recomputing full-res `cv2.cvtColor(RGB2HSV)` and `19×19` morphological dilation + connected components on 640×480 inside every single call.

---

## 1. Master Technique Catalog (30 Concrete Techniques, Ranked)

Rankings combine: **(1) Live Camera Score impact (40 pts, esp. `NG->OK=0` & pure RGB attack), (2) Creativity/Engineering value (40 pts), (3) Presentation impact (20 pts), (4) Safety on clean/normal light, and (5) Speed (<100 ms).**

---

### Tier 1 — Highest-Impact Breakthroughs (Rank 1–10)

#### Rank 1. Forward-Model Spectral Relighting of RGB Golden Boards (`T_R, T_G, T_B`)
- **What it fixes:** `which_board` match collapse under pure/saturated RGB LEDs (red, green, blue, yellow, cyan, magenta) where blue-opponent is dead or pure noise; eliminates dividing by zero.
- **Why it works (Physics / Literature):** Under Lambertian image formation with diagonal color constancy (von Kries / Maloney & Wandell 1986), an object with reflectance $(R_R, R_G, R_B)$ under illuminant $\mathbf{E}=(E_R,E_G,E_B)$ produces $I_c(x,y) = E_c R_c(x,y) + n_c$. Trying to invert $I_c / E_c$ when $E_c \approx 0$ is mathematically ill-posed (divides noise by ~0). Instead, we store compact 3-channel golden board reflectance templates $(T_R, T_G, T_B)$ (`32×12` per channel, median of VisA `train` good boards, ~3 KB total) and **solve the forward problem**: compute per-channel SNR weight $w_c = E_c^2 / \sum_k E_k^2$ from the measured illuminant $\hat{\mathbf{E}}$, and evaluate SNR-weighted multi-channel NCC $\sum_c w_c\,\text{NCC}(I_c, T_c)$ blended smoothly with `blue_opponent` NCC via `color_trust`. Under pure 630 nm red light ($w_R \approx 1$), the camera's clean red channel matches directly against the board's exact red-channel template $T_R$ (dark blue solder mask, bright silkscreen/metal) with **zero noise amplification**!
- **How to measure:** Compare `match` score and board-type/flip accuracy on `contest+light_strong` and `light_mono` (0–5% ambient) in `big_shot.py`.
- **Risk:** Low — when `color_trust = 1.0` (normal light), reduces smoothly to full RGB + blue-opponent matching. Slight template string size increase (~+5 KB in `script.py`).
- **Cost:** `< 0.4 ms` per candidate (4 small `32×12` dot products).

#### Rank 2. Forward-Model Spectral Relighting of RGB Part Templates (`PART_REFS_RGB`)
- **What it fixes:** Part-template NCC degradation under pure red/green/blue/yellow LEDs where the contrast between blue solder mask, silver pads, black epoxy, and white housing shifts dramatically per wavelength.
- **Why it works (Physics / Literature):** Same forward reflectance model (Maloney & Wandell 1986) applied to each part (`grille_L/R`, `g_in_L/R`, `U1/U2/U3`, `pot`, `led_clear`, `led_black`, `usb`). Under blue LED, the blue PCB is bright so black IC epoxy has maximum contrast in `B`; under red LED, the blue PCB is dark so bright metallic pins, silkscreen, and white transducer rims dominate in `R`. Storing per-channel mean templates `(P_R, P_G, P_B)` (or computing SNR-weighted `sum(w_c * NCC(patch_c, P_c))`) matches the exact physical appearance at every bulb wavelength!
- **How to measure:** OK/NG score separation gap per part under `light_strong` and `light_mono` across all 7 colors.
- **Risk:** Medium code size (~+22 KB base-36 strings; total `script.py` stays ~75 KB, well within app JSON limits). Verify no degradation on `clean` / `contest`.
- **Cost:** `~2 ms` per board (only 1–3 small patches per detected board, and skip channels with $w_c < 0.05$).

#### Rank 3. Anti-Glare Structural Gating for `fc75` USB & `irmod` IR LEDs (Hard `NG -> OK = 0` Guard)
- **What it fixes:** **100% of observed glare `NG -> OK` errors** (USB missing passing as OK; IR clear LED missing passing as OK when a smooth white glare blob lands on the empty footprint).
- **Why it works (Physics):** Specular glare on glossy paper is an additive smooth Gaussian veil $I' = (1-g)I + g$ with **low spatial gradient (no sharp edges)** and **zero part geometry**, whereas real micro-USB metal sockets and curved IR LED lenses have sharp high-gradient structural boundaries and positive NCC correlation.
  - For `usb`: cap/gate the non-shape color terms (`usb_nb`, `usb_loc_out`) using local **glare subtraction** (compare protrusion against an interpolated linear ramp from flanking background so smooth glare cancels out!) + **structural boundary edge energy** (`usb_edge`) + minimum shape gate (`m_usb`), so smooth glare with `m_usb <= 0.15` can NEVER reach `T["usb"]`.
  - For `led_clear`: replace additive `0.6*clr_dist + 0.3*clr_edge` with edge-gated & locally detrended score so `clr_dist` alone with zero curved-lens edges NEVER exceeds `T["led_clear"]`.
- **How to measure:** `NG -> OK` count and OK recall on `contest+white+glare`, `contest+white+glare+shadow`, and targeted glare-on-missing-part stress tests.
- **Risk:** Over-tightening could flag very blurry intact USB/IR LEDs as NG — guard by testing on `heavy_blur` and `contest` N=8.
- **Cost:** `< 0.5 ms`.

#### Rank 4. Spatially-Varying 2D Illumination Envelope + Robust White-Patch (`spatial_light_fix`)
- **What it fixes:** Side-mounted RGB bulb spatial color/brightness falloff, clipped bulb/glare hotspots disabling global white-patch, and rolling-shutter two-color frames.
- **Why it works (Literature):** Multi-Scale Retinex / Local Space-Variant White-Patch (Land & McCann 1971; Jobson et al. 1997; Barnard et al. 2002). Because the official stand base and card border are white ($R \approx 1$), the local bright non-clipped envelope across a `6×6` (or `4×8`) spatial grid directly samples the smooth 2D illuminant field $E(x,y,c)$. Using the 90th–95th percentile per cell (ignoring hard-clipped `>=252` pixels unless entire cell is clipped), filling dark photo-mat interior cells via smooth 2D interpolation/morphological closing from surrounding paper/desk cells, and applying Wiener-damped gain recovers uniform color across the entire frame—even with a bulb on one side or two colors top-vs-bottom!
- **How to measure:** Accuracy & `match` on `light_strong`, `light_mono`, `flare`, `rolling`, and `awb_lag`, plus **0 pixels modified** on normal clean/contest frames (gated by `CAST_MIN`).
- **Risk:** If a huge colored object (without white border) occupies a grid cell, local white-patch could desaturate the blue PCB itself! **Mitigation:** Exclude blue-dominant PCB pixels or fit a smooth low-order 2D polynomial / large-scale envelope (`sigma ~ 0.35 * max(H,W)`) constrained to non-PCB bright pixels, and fall back gracefully to global percentile if card fills frame.
- **Cost:** `~2–3 ms` (computed on `1/4` downsampled grid, bilinearly upsampled).

#### Rank 5. Noise-Aware Wiener / Tikhonov Gain Cap + `Y_MRC` (Maximum-Ratio Combining) Optimal Monochrome
- **What it fixes:** `grille -> OK` (`NG -> OK`) under `light_strong` (caused by `6×` gain amplifying JPEG noise into fake grille mesh texture!) and noise blowup under 0–5% ambient pure LEDs.
- **Why it works (Signal Processing / Literature):** Under additive white sensor noise $\sigma^2$, the optimal linear combination maximizing SNR of $I_c = E_c R + n_c$ is **Maximum-Ratio Combining (MRC)** (Brennan 1959): $Y_{\text{MRC}} = \sum_c \frac{E_c}{\sum_k E_k^2} I_c$ (normalized to `[0, 255]`). Standard `RGB2GRAY` (`0.299R + 0.587G + 0.114B`) wastes 88% of signal under pure blue LED while mixing in 2 noisy stretched channels! Meanwhile, damping dead-channel gain with Wiener regularization $g_c = \frac{E_{\max} E_c}{E_c^2 + \lambda^2}$ prevents amplifying dead channels by `6×`, and feeding `Y_MRC` (with noise-floor subtraction in `disc_score`) kills fake noise texture on missing grilles completely.
- **How to measure:** `NG -> OK` on `contest+light_strong` and `light_mono`, plus `grille` texture separation (OK vs NG) under red/green/blue/yellow LEDs.
- **Risk:** Very low — under white light ($E_R \approx E_G \approx E_B$), `Y_MRC` equals standard luminance and Wiener gain equals `1.0`.
- **Cost:** `< 0.5 ms`.

#### Rank 6. Color-Free Structural PCB Localization (`find_board_mono` + `photo_region_mono`)
- **What it fixes:** Complete localization failure (`measure_none` / `match_low`) under pure 0–5% ambient red, green, or yellow LEDs where no blue pixels exist.
- **Why it works (Physics / CV):** Even in 1-channel monochrome light, the physical scene geometry is unchanged:
  1. `photo_region_mono`: In `Y_MRC`, the bright white paper margin always encloses the dark VisA photo rectangle (`Y < local_thr`). Validating the 4-corner convex hole via OWLv2 box overlap + internal Sobel edge density (instead of `blue_in_hole`) recovers the exact card quad and perspective dewarp in pure monochrome!
  2. `find_board_mono`: Inside the dark featureless VisA photo mat (or OWLv2 box), the mat perimeter gives a clean estimate of background intensity $m_{\text{bg}}$; the PCB stands out via **dense Sobel edge energy + intensity deviation $|Y_{\text{MRC}} - m_{\text{bg}}|$**, closed morphologically → largest component → `minAreaRect`! Competing inside `cand_select` via forward-relit `which_board` means it ONLY wins when it beats color candidates (zero regression on normal light!).
- **How to measure:** Board localization recall and accuracy on `light_mono` (especially pure red, green, yellow) and `light_strong`.
- **Risk:** Could slightly overestimate bounding box if pins/shadows around PCB have strong edges — mitigated by morphological opening of thin pin lines, aspect-ratio prior `AR_TRUE`, and multi-scale refinement against golden board.
- **Cost:** `~4 ms` (only runs when `color_trust < 0.5` or best color candidate `match < 0.72`).

#### Rank 7. Quality-Gated Continuous-Mode Temporal Voting & Frame-Count Hysteresis (`Q`-Weighted Window)
- **What it fixes:** Broken continuous-mode voting on Intel Arc (`HOLD_SEC=0.7 s < 1.0 s/frame`!), LED flickering under the 0.3 s cycling RGB bulb, and transient glare/blur spikes during live demo.
- **Why it works (Control / Estimation Theory):** At ~1 fps under a 0.3 s cycling RGB bulb, roughly 1 in 4–7 frames lands on white/cyan/yellow (high `color_trust`) while others land on harsh pure red/blue/green.
  - Define frame quality $Q = \text{match} \cdot (0.30 + 0.70 \cdot \text{color\_trust}) \cdot (1 - 0.5 \cdot \text{glare\_board})$.
  - Replace wall-clock `2.0 s` window with a **frame-count buffer** (last 7 frames, max wall age `10.0 s`, auto-reset immediately when board center jumps `> 45 px`, type changes sharply, or OWLv2 detects NO board for 1–2 frames).
  - Vote by $Q^3$ so 1 clean white/high-trust frame outweighs multiple saturated attack frames.
  - Hold `_last_good` for up to **2 bad frames** (max `3.0 s`) ONLY while OWLv2 still sees a board at the same location (so removing the card turns lights off immediately!).
  - In **snapshot mode** (`history=[]` or time gap `> 10 s` / new card): single-frame verdict fires immediately with zero lag!
- **How to measure:** Simulated 10-card continuous video benchmark (`scratch/sim_continuous.py`) with 0.3 s cycling RGB bulb + glare + card swaps: per-card accuracy, flicker count, switch latency, `NG -> OK`.
- **Risk:** If judge swaps two *different* cards of the *same* board type (`front OK` → `front NG`) at the exact same pixel `(cx, cy)` without leaving an empty frame in between, holding too long could delay switching! **Mitigation:** Also reset history if image pixel difference inside the board (on `Y_MRC`) OR frame-to-frame part-score jump exceeds a change-detection threshold (`|score_now - score_prev| > 0.25` on a high-quality frame), AND detect hand-entering motion between cards!
- **Cost:** `< 0.1 ms`.

#### Rank 8. Glare-Detrended & Texture-Protected Grille Scoring + Noise-Floor Subtraction (`front`)
- **What it fixes:** Both **OK→NG glare false alarms** (20/58 errors in `READY.md`) AND **`grille -> OK` under noisy `light_strong`**!
- **Why it works (Physics):**
  1. Fit & subtract a local 2D plane inside each transducer ROI before computing `wpad` and `tex` so a smooth glare gradient doesn't look like a bright missing white pad.
  2. Estimate background noise floor `hf_noise` from the smooth outer rim/board pixels and compute `tex_clean = max(0, hf_inner - 1.2 * hf_noise)` so 6× stretched sensor noise on a smooth missing grille scores `0` instead of passing as mesh!
  3. On an intact grille under veiling glare $I'=(1-g)I+g$, `wpad` increases because glare brightens the inner mesh toward the rim, *but* genuine mesh still exhibits high normalized NCC (`m_gin` is affine-invariant!) and clean texture `tex_n`. Softening the `wpad` penalty *only* when `m_gin > 0.65` (proven genuine grille geometry, never true for flat missing pads!) rescues glared OK grilles with zero `NG -> OK` risk!
- **How to measure:** OK recall + `NG -> OK` on `contest+white+glare+shadow` and `contest+light_strong` / `light_mono`.
- **Risk:** Must verify on missing-grille cards (`01, 06, 07, 12, 18` + all VisA train NG grilles) that `m_gin` never exceeds the safe gate.
- **Cost:** `< 0.4 ms`.

#### Rank 9. Local-Collar Color-Free + Glare-Resistant IC & Trimpot Verification (`back` & `irmod`)
- **What it fixes:** **21 OK→NG IC false alarms** under glare in `READY.md`, plus `ic` and `pot` collapse under pure red/green/yellow monochromatic LEDs where blue hue/saturation vanish.
- **Why it works (Physics):**
  - *IC (`back` U1/U2/U3):* Instead of relying only on global `V_plane` and blue-excess `z.be`, sample an **immediate PCB collar** tightly surrounding each IC footprint (`U1/U2/U3`). Under local glare or local shadow, BOTH the IC epoxy and its collar shift together, so the dark charcoal epoxy stays **darker than its local collar** (`V_core < 0.92 * V_collar`) AND has low internal texture variance vs empty solder pads! Blend `ic_nb` weighted by `color_trust * (1 - glare_ic)` with SNR-weighted RGB NCC `m_U` and local-collar darkness/edge confirmation.
  - *Trimpot (`irmod` `pot`):* Under pure red/green/yellow light, `pot_lb` (light-blue hue) drops to 0. However, the trimpot's **bright square body + white Phillips cross-slot** remains brighter than the surrounding PCB collar in ALL 3 channels (R, G, B) and yields strong `m_pot` (SNR-weighted RGB NCC) + high internal cross-slot edge energy. Blending `pot_lb` via `color_trust` with `m_pot` + bright-body/edge cue keeps `pot` accurate in 1-channel light!
- **How to measure:** `back` and `irmod` OK/NG separation on `light_mono`, `light_strong`, and `contest+white+glare+shadow`.
- **Risk:** Silver solder pads on an empty IC footprint are *brighter* than collar (never darker), so local-collar darkness cannot cause `NG -> OK`; still verify on all VisA `train` NG ICs & trimpots!
- **Cost:** `< 0.5 ms`.

#### Rank 10. Half-Resolution Vectorized `find_board` + Cached HSV/BE (3× Speedup → `< 40 ms` Everywhere!)
- **What it fixes:** `my_filter` hitting `120 ms` median / `560 ms` max under `light_strong` (violating the `< 100 ms` gate!).
- **Why it works (Systems Engineering):** Running morphological ops (`19×19` dilation!), `connectedComponentsWithStats`, and `cvtColor(RGB2HSV)` 12–15 times at `640×480` wastes ~90 ms. Precomputing `hsv` and `be` **once** at half resolution (`320×240`) and scaling the resulting `minAreaRect` back by `2×` before extracting the full-resolution `400 px` `upright()` crop gives **4× faster localization** with sub-millimeter (`±1 px`) identical geometry! Also deduplicate redundant hypotheses when `work_img is image` or `best_box is None`.
- **How to measure:** `ms_median` and `ms_max` in `tools/stress.py` across `clean`, `contest`, `light_strong`, `light_mono`; verify 0 accuracy drop.
- **Risk:** Very tiny distant boards (`< 40 px` wide) could lose thin blue strips at `0.5×` — guard by only downscaling when `max(H, W) >= 480` and adjusting `min_size` proportionally.
- **Cost:** **Negative cost (saves ~70–90 ms/frame!)**.

---

### Tier 2 — Strong Complementary Upgrades (Rank 11–20)

#### Rank 11. Two-Point Dark+White Affine Flare Removal (Veiling Bulb Flare Subtraction)
- **What it fixes:** Bulb-in-frame / lens veiling flare (`I = R*E + F`) where multiplicative white balance leaves milky washed-out blacks and low contrast.
- **Why it works (Literature):** Dark Channel Prior / haze removal (He, Sun, Tang 2009). When a strong colored cast is present AND the dark floor (2nd percentile of the image / dark photo mat) is abnormally elevated (`p02_c > 0.15 * p95_c`), subtracting `0.75 * p02_c` before scaling restores true black level and contrast.
- **How to measure:** Accuracy on `flare` mode (`fx_harsh.py`) and check 0 regression on normal/low-contrast images.
- **Risk:** Over-subtracting black point in dim noise-heavy scenes clips dark IC details — strictly gate by elevated dark floor (`p02 > 22` and `p02 / p95 > 0.18`).
- **Cost:** `< 0.4 ms`.

#### Rank 12. Explicit Specular Glare Map (`detect_glare`) & "Unknown / Abstain on Blinded Part" Policy
- **What it fixes:** Catastrophic `NG -> OK` when an ultra-bright 90%+ clipped glare blob completely erases a part zone (literally 255 white pixels — zero information physically recoverable!).
- **Why it works (Physics):** Detect pixels where `(V > 235) & (S < 28)` OR `(V > max(205, 1.45 * V_plane)) & (S < 35) & (local_edge < low_thr)` inside the board/part ROI. If `hard_glare_frac > 0.45` inside a part zone:
  - Never allow non-shape brightness/color scores to pass that part as OK.
  - In continuous mode, mark frame quality `Q *= 0.15` so temporal voting holds the clean verdict.
  - In snapshot mode, flag glare warning in HUD and do not pass an unconfirmed missing part as OK.
- **How to measure:** `NG -> OK` on `contest+white+glare` and extreme `glare_90` stress tests.
- **Risk:** Must not trigger on white transducer plastic housings (`front` outer rim) — restrict glare-blind check to inner part cores and require smooth low-gradient signature.
- **Cost:** `< 0.4 ms`.

#### Rank 13. Gradient-Magnitude Golden Board Channel (`T_edge`) for Illumination-Invariant Matching
- **What it fixes:** Ambiguous board type or 180° flip decisions under extreme monochromatic light where brightness polarity shifts relative to grayscale templates.
- **Why it works (Literature):** Edge / gradient-magnitude representations (Steger 2001, industrial shape-based matching) are invariant to contrast polarity and smooth illumination gradients. Adding a `32×12` normalized Sobel magnitude template per board (`T_edge`) provides a 3rd structural channel alongside relit RGB and blue-opponent.
- **How to measure:** Board type + flip accuracy on `light_mono`, `flare`, and `glare`.
- **Risk:** Blurry distant images weaken gradient magnitudes — normalize per-crop (`_z(...)`) and keep modest weight (`0.20–0.25`) only when `color_trust` is low.
- **Cost:** `< 0.3 ms`.

#### Rank 14. Clean-Feed `my_preprocess` (Noise-Capped Spatial Light Fix for OWLv2)
- **What it fixes:** OWLv2 box misses (`owl_no_board`) or clipped boxes under pure monochromatic LEDs, rolling shutter two-color frames, and bulb-in-frame flare.
- **Why it works:** OWLv2 is a ViT-B/16 CLIP-pretrained detector trained on natural RGB images. Feeding raw neon-red or 6× noise-amplified purple garbage hurts its confidence, whereas feeding our **spatially-normalized, Wiener-damped** image (or clean `Y_MRC` when `color_trust < 0.15` so dead channels aren't amplified into rainbow noise!) gives OWLv2 a clean natural-looking board every time.
- **How to measure:** OWLv2 `[board]` recall (`score >= 0.10`) and IoU on `light_mono`, `rolling`, `flare`, `awb_lag`, `dim`.
- **Risk:** Changes OWLv2 detections, so must cache OWLv2 boxes per `my_preprocess` variant in Phase B! Verify **bit-exact no-op** on normal frames (`cast < CAST_MIN`).
- **Cost:** `~2–3 ms` (runs once in `my_preprocess`, and can cache illuminant params or reuse lightweight call in `my_filter`).

#### Rank 15. Shades-of-Gray (`p=6`) + Gray-Edge Illuminant Validation (Borderless / Wood-Desk Robustness)
- **What it fixes:** White-patch failure when the paper border is cropped off, occluded by a hand, or sitting on a colored/wood desk where the brightest 3% isn't white paper.
- **Why it works (Literature):** Finlayson & Trezzi (2004) showed Minkowski `p=6` norm ("Shades of Gray") matches complex gamut-mapping accuracy with 1 line of NumPy; van de Weijer, Gevers & Gijsenij (2007) ("Gray-Edge") showed the `p`-norm of image gradients `||∇I_c||_p` estimates illuminant color accurately even when the scene lacks white surfaces! Checking agreement between spatial white-patch and `p=6` Shades-of-Gray prevents locking onto a single colored glare or wood highlight.
- **How to measure:** Accuracy on `wood+hand+clip_edge+light_strong` in `fx_harsh.py`.
- **Risk:** On a single blue PCB filling >60% of the frame, Shades-of-Gray has a slight blue bias — only use as a sanity guard / fallback when bright white-paper border pixels are sparse (`< 4%` of frame).
- **Cost:** `< 0.5 ms` on 1/4-res image.

#### Rank 16. Upgraded Card-Border 2D Planar White Balance (`apply_paper_wb` v2)
- **What it fixes:** Residual local tint inside the photo card after global/coarse light fix (especially under side-mounted bulb falloff and camera AWB lag).
- **Why it works:** Once `photo_region` (or `photo_region_mono`) locates the exact paper border ring tightly framing the photo mat, that border is *guaranteed* white paper right next to the PCB! Removing v4's narrow `[0.70, 1.42]` clamp (when `color_trust > 0.20`), excluding clipped glare pixels (`V > 250`) and skin/hand pixels, and fitting a 2D linear plane `E_ring(x,y,c)` removes residual tint gradients across the PCB with millimeter precision.
- **How to measure:** Accuracy on `light_strong`, `awb_lag`, `rolling`, and `white+shadow`.
- **Risk:** If a hand or wood desk touches the ring, non-white pixels could bias the plane — mitigate via median/trimmed-percentile filtering inside the ring.
- **Cost:** `< 1.0 ms`.

#### Rank 17. Rolling-Shutter Row-Profile Color Constancy (`E(y, c)`)
- **What it fixes:** Two-color split frames when the 0.3 s cycling RGB bulb changes color mid-exposure on a CMOS rolling-shutter webcam (e.g., top half Red, bottom half Blue!).
- **Why it works (Camera Physics):** CMOS webcams expose row-by-row top-to-bottom. A color switch creates a horizontal band boundary where illuminant $E$ is a function of row $y$ (`E(y, c)`). Computing the 92nd percentile per horizontal strip (e.g., 16 strips, smoothed with 1D median/Gaussian filter, excluding PCB interior or using left/right card-border strips) corrects BOTH the top color and bottom color independently!
- **How to measure:** Accuracy on `rolling` mode (`fx_harsh.py`).
- **Risk:** If a horizontal strip cuts straight across a wide blue PCB with no white border on left/right, row-92% could dip onto the PCB — mitigate by checking strip brightness consistency and blending smoothly with the 2D spatial envelope.
- **Cost:** `< 0.5 ms`.

#### Rank 18. Sub-Pixel / Local Translation-Scale-Angle Alignment Refinement on Relit Golden Board
- **What it fixes:** Slightly loose or skewed `minAreaRect` boxes from monochrome edge segmentation (`find_board_mono`) or heavy perspective tilt where component zones shift by 3–6% of board length.
- **Why it works:** Once `find_board` or `find_board_mono` gives an initial oriented crop (`400×H`), testing tiny shifts/scales (`±3%` scale or `±2°` angle) ONLY when `match ∈ [0.40, 0.72]` locks the board onto the golden coordinate frame before zone slicing! (Note: v4 rejected 32×12 integer pixel shift because 1 cell was 12.5 px = 3.1%; refining in continuous affine `rect` space at `±1.5%` steps is 4× finer!).
- **How to measure:** Accuracy on `light_mono`, `heavy_tilt`, and `clip_edge`.
- **Risk:** Adds extra `upright` warps if run unconditionally — strictly gate to `match < 0.70` and test only 4–6 small perturbations.
- **Cost:** `~2 ms` when triggered.

#### Rank 19. High-Pass / Locally-Detrended Part NCC (Veiling-Glare & Illumination-Ramp Invariance)
- **What it fixes:** Part NCC dropping when a sharp glare edge or half-board shadow edge cuts directly across a single part (e.g., half of `U2` or `usb` is in shadow, half in glare — violating constant-illuminant assumption of standard NCC!).
- **Why it works (Math):** Standard `TM_CCOEFF_NORMED` is invariant to *constant* affine shift $aI+b$ across the patch, NOT to a linear ramp $aI + b_0 + b_x x + b_y y$! Subtracting a coarse Gaussian background (`I_hp = I - GaussianBlur(I, sigma=part_w/2)`) from both the patch and reference removes linear shadow/glare ramps completely while keeping all part structure intact!
- **How to measure:** Part score separation on `contest+white+glare+shadow` and `shadow` hazards.
- **Risk:** May slightly reduce discrimination of large uniform-intensity features (like solid black IC body vs uniform background) — combine with regular NCC (`max` or weighted blend), don't replace blindly!
- **Cost:** `< 0.5 ms`.

#### Rank 20. Championship Live AOI HUD (`my_draw`) with Light-Attack Badge & Before/After PiP
- **What it fixes:** Maximizes **Creativity (40%)** and **Presentation (20%)** points during live judging!
- **Why it works:** When the judge shines the flashing RGB bulb over the webcam in Round 2:
  - Main viewport displays the **corrected/clean board** (or clean overlay on the judge's live frame) with oriented PCB polygon, green/yellow part boxes (`U1 MISS`, `usb MISS`), `match%`, and a live status pill: **`LIGHT ATTACK: RED -> RELIT`** / **`GLARE GUARD`** / **`TRUST HOLD`**.
  - A compact `136×102` Picture-in-Picture inset in the bottom-right corner displays the **raw color-attacked frame** (when `cast >= CAST_MIN`) labeled `RAW INPUT`, visually proving in real time that our algorithm is defeating the light attack live!
- **How to measure:** Visual inspection of rendered preview sheets (`scratch/hud_preview.jpg`) + latency `< 1 ms` + fuzz test on odd image sizes.
- **Risk:** Ensure `my_draw` never crashes if `found` is empty or image is small (`< 200 px`). Also check whether `siitec_app.py` passes the *raw* `image` to `my_draw` — yes, `my_filter` can pass a tiny `cast_info` dict inside `found[0]` (like `"attack": "RED"`, `"trust": 0.92`, `"glare": False`) without storing huge arrays in `found`!
- **Cost:** `< 0.8 ms`.

---

### Tier 3 — Specialized / Situational Techniques (Rank 21–30)

#### Rank 21. Log-Chromaticity Illumination-Invariant Blue Contrast (`log_be`)
- **What it fixes:** Blue PCB segmentation drift under varying exposure/brightness and non-linear camera tone curves (`light_mild`/`light_strong` + AWB lag).
- **Why it works (Literature):** Finlayson, Hordley & Drew (2004) showed that in log-RGB space, multiplicative scaling $(E_R, E_G, E_B)$ becomes a constant additive offset: $\log(I_B) - \frac{1}{2}(\log I_R + \log I_G) = [\log R_B - \frac{1}{2}(\log R_R + \log R_G)] + [\log E_B - \frac{1}{2}(\log E_R + \log E_G)]$. Subtracting the white paper border's log-blue-excess yields a strictly **exposure- and brightness-invariant** blue-PCB map!
- **How to measure:** Segmentation IoU / `match` on `light_strong` and `awb_lag`.
- **Risk:** Undefined / noisy when any channel approaches 0 (pure monochromatic LED) — strictly gate to `color_trust > 0.25`.
- **Cost:** `< 1.0 ms` at half-res.

#### Rank 22. Adaptive Denoise Gate for Very Low Light & Heavy Gain Stretch (`dim`)
- **What it fixes:** High-ISO grain under very dim lighting (`dim` mode) inflating `tex`/`tex_n` and breaking `find_board` connected components.
- **Why it works:** Estimate noise standard deviation $\hat{\sigma}$ via Immerkaer (1996) fast `3×3` Laplacian MAD (`< 0.3 ms`). When $\hat{\sigma} > 6.0$ (heavy ISO noise or heavy channel stretch), apply fast `cv2.GaussianBlur(3×3)` / `medianBlur(3)` before `find_board` and subtract `k * sigma` from high-frequency texture metrics.
- **How to measure:** Accuracy and `NG -> OK` on `dim+shadow+glare` and `light_strong`.
- **Risk:** Blurring crisp normal images hurts mesh texture — strictly gated by $\hat{\sigma} > 6.0$.
- **Cost:** `~0.5 ms` only when noisy.

#### Rank 23. Skin-Tone / Hand-Intrusion Masking Along Card Border
- **What it fixes:** A judge's hand/fingers resting on the card corner distorting `apply_paper_wb` or breaking `photo_region` 4-corner quad approximation.
- **Why it works:** In YCrCb space (under normal/corrected light: `Cr ∈ [133, 173], Cb ∈ [77, 127]`), skin pixels are easily excluded from white-paper WB estimation; and using a robust convex-hull / line-fitting quad estimator tolerates 1 occluded card corner.
- **How to measure:** Accuracy on `hand` mode in `fx_harsh.py`.
- **Risk:** Under colored light, YCrCb skin thresholds shift — only apply after light normalization when `color_trust > 0.4`.
- **Cost:** `< 0.5 ms`.

#### Rank 24. Partial Edge-Clipped Card Support (`clip_edge` Multi-Border Pad)
- **What it fixes:** Card pushed partially off the camera edge (1 or 2 sides clipped) causing `photo_region` to miss the card and lose perspective/WB.
- **Why it works:** v4's Pass 3 pads all 4 image edges with `1` and checks `require_touch >= 0.38`, which works in color mode; extending the exact same edge-padded `RETR_CCOMP` check to `photo_region_mono` (using OWLv2 box overlap!) rescues edge-clipped cards under pure colored light and white desks too!
- **How to measure:** Accuracy on `clip_edge` and `wood+hand+clip_edge`.
- **Risk:** Low (gated by OWLv2 box overlap and aspect-ratio bounds).
- **Cost:** `< 0.5 ms` fallback only.

#### Rank 25. Census / Local Rank Transform Texture Descriptor for Grille & IC Pins
- **What it fixes:** Grille mesh and IC pin detection under nonlinear tone curves, severe gamma shifts, or partial glare.
- **Why it works (Literature):** Zabih & Woodfill (1994) rank/census transform encodes only ordinal pixel comparisons `I(x+dx) > I(x)`, making it 100% invariant to any monotonic brightness/gamma/contrast mapping. Measuring local center-surround rank transitions inside the grille inner disc differentiates periodic mesh from flat missing pads without intensity thresholds.
- **How to measure:** OK vs NG AUROC on `front` grilles across `glare`, `shadow`, `light_mono`, `heavy_blur`.
- **Risk:** Sensitive to high-ISO noise unless dead-band `|I(p) - I(q)| > max(4, 2*sigma_noise)` is used (Modified Census / Local Ternary Pattern, Tan & Triggs 2010).
- **Cost:** `~0.5 ms` on tiny `60×60` grille patch.

#### Rank 26. Per-Channel Best-Channel NCC Fallback (`max_c NCC(I_c, T_c)`)
- **What it fixes:** Unknown/extreme non-standard bulb spectra or partial-frame color casts where global `E` mis-estimates the best local channel on the board!
- **Why it works:** Even if illuminant estimation `E` is imperfect (e.g., rolling shutter or spotlight), at least ONE of `(R, G, B)` on the board itself has high local contrast (`std(crop_c)`) and clean signal! Weighting channels by **local board-patch SNR** (`std(crop_c)^2` or `p95(crop_c) - p05(crop_c)`) instead of only global frame `E` makes forward-model relighting **locally self-calibrating** — even on rolling-shutter two-color frames!!
- **How to measure:** Compare global-`E` weighting vs local-patch SNR weighting on `rolling`, `flare`, `light_mono`.
- **Risk:** Very low; under normal light all 3 channels have high local contrast.
- **Cost:** `< 0.2 ms`! *(Strong candidate to combine directly with Rank 1 & 2!)*

#### Rank 27. Multi-Hypothesis Orientation Verification via Aspect Ratio + Pin-Row Asymmetry
- **What it fixes:** Occasional 180° flip confusion on symmetrical-looking boards (`front` under heavy blur/glare/pure red light) which would check `grille_L/R` fine, or on `back` (`U1` vs `U3` swapped if flipped 180° → false IC miss!).
- **Why it works:** On `back`, the 4 protruding header pins sit on ONE long edge; on `front`, the crystal oscillator sits on ONE long edge; on `irmod`, the 2 LEDs stick out on ONE end (`x > 1.0`) and 3 pins on the other (`x < 0.0`). Checking the golden template over a slightly padded crop (`pad = 0.08`, capturing pins/LEDs!) breaks 180° symmetry even in monochrome!
- **How to measure:** Flip error rate (`wrong flip` diagnostics) on `light_mono` and `heavy_blur`.
- **Risk:** Adding padding changes template geometry (would need new padded golden boards); test whether RGB `T_R, T_G, T_B` already gets 100% flip accuracy first before adding padded templates.
- **Cost:** `0 ms` if existing `32×12` RGB templates suffice.

#### Rank 28. Snapshot-Mode Safe Abstention / Uncertainty Policy vs Wrong-Color Penalty
- **What it fixes:** Scoring math in the manual! Look at the scoring table:
  - Right board + right verdict = **4 pts** (Red LED 2 + RGB 2).
  - `NG -> OK` = **0 pts** (Red LED wrong 0 + RGB wrong 0).
  - `no board` (`LED R 0, RGB 0 0 0`) on NG = **0 pts**; on OK = **2 pts** (Red LED 0 matches OK!).
  - Wrong NG color on NG (e.g., red instead of blue) = **2 pts** (Red LED 1 is STILL right!).
  - **Insight:** In snapshot mode, returning `no board` on a genuinely readable NG throws away 4 pts, while falsely returning `OK` on an NG throws away 4 pts AND risks safety! So our goal is NOT to lazily abstain, but to **actually solve** 1-channel light via Forward-Model Spectral Relighting (Ranks 1, 2, 6, 9) so snapshot mode gets **~98–100% right answers**, while ONLY refusing to call a glare-blinded missing part "OK"!
- **How to measure:** Expected tournament points per 10-card round (`points / 40`) in addition to raw accuracy and `NG -> OK`.
- **Risk:** None (aligns engineering metric directly with actual competition scoring!).
- **Cost:** `0 ms`.

#### Rank 29. Asymmetric NG-Safety Tie-Breaker in Continuous Voting
- **What it fixes:** Prevents a single slightly noisy `OK` frame from flipping an `NG` card to `OK` when a part sits near the decision boundary.
- **Why it works:** In continuous `Q`-weighted voting, require `OK` score share to exceed `0.55` (instead of `0.50`) when a confirmed `NG` vote with `Q >= 0.4` exists in the recent window — negligible effect on healthy OK boards (which vote OK ~100%), while providing an extra safety barrier against `NG -> OK`.
- **How to measure:** Continuous-mode `NG -> OK` and OK recall on `sim_continuous.py`.
- **Risk:** Could delay switching from an NG card to an OK card by 1 frame if history isn't reset — solved by Rank 7's card-swap detector!
- **Cost:** `0 ms`.

#### Rank 30. OWLv2 Prompt Robustness Check Under Extreme Light (`prompts.txt`)
- **What it fixes:** Verifies whether `"a blue circuit board"` in `prompts.txt` causes OWLv2 confidence drop when the PCB looks red/green/yellow/black under pure monochromatic light (even after `my_preprocess`).
- **Why it works:** Currently `prompts.txt` has 3 queries: `"a blue circuit board"`, `"a printed circuit board"`, `"an electronic module"`. Because OWLv2 takes the **max** across prompts in `[board]`, the color-free queries `"a printed circuit board"` and `"an electronic module"` already cover non-blue boards! Testing whether adding `"a rectangular circuit board"` or `"an ultrasonic sensor module"` improves recall under `light_mono` / `dim` / `flare` is quick and clean (only adopt if strictly better with 0 regression).
- **How to measure:** OWLv2 recall (`score >= 0.10`) and localization accuracy across `light_mono`, `dim`, `flare`, `clean`, `contest`.
- **Risk:** Extra prompts slightly increase OWLv2 text-matching false positives on cluttered desks (e.g., wood/hand); default is to **keep original `prompts.txt`** unless a clear recall gap appears!
- **Cost:** `< 1 ms` in OWLv2 text head.

#### Rank 31 (Bonus Real-Room Discovery — Tier 1 Priority!). Card-Local 2D Planar Spotlight Calibration via Adaptive `max(R,G,B)` Hole + 16-Sector IRLS Plane Fit
- **What it fixes:** Real venue RGB spotlight held right next to the card (`Downloads\slop\43296_0`–`43304_0`, `S__4628485_0`), where a steep color/brightness gradient crosses the card itself (left side neon green/red, right side pale white) while the wooden table and room floor stay neutral; ALSO fixes wood-desk AWB cooling turning white paper cyan (`43294_0`), which tricks `blue_mask` into swallowing the paper border!
- **Why it works (Physics):** Under ANY bulb color (neon red/green/blue/purple or AWB cyan), the paper border is always brighter than the dark VisA photo mat in `V = max(R, G, B)`. Finding the dark 4-corner photo-mat hole tightly overlapping OWLv2's `[board]` box via fast downsampled local adaptive thresholding (`~3 ms`), sampling 16 angular sectors around the paper border ring (upper-55% brightness per sector to skip `"01 NG"` printed text), and fitting a 1-step IRLS 2D linear plane $E_{\text{card}}(x,y,c) = a_c + b_c x + d_c y$ strictly in card-local coordinates removes the entire steep spotlight color gradient AND AWB cyan shift BEFORE perspective dewarp and AOI inspection — completely immune to wood desks, hands, black phones, or white floor tiles outside the card!
- **How to measure:** Real-photo accuracy on `Downloads\slop` single-card set (22 real photos) + simulated `spotlight` mode + `light_strong` / `light_mono` / `harsh_suite`.
- **Risk:** Must keep `E_card` strictly bounded to the card ROI (never extrapolate linearly outside the card!) and verify `ov >= 0.40` with OWLv2 box so dark background objects (shoes/phones) are never mistaken for the card.
- **Cost:** `~3–4 ms` (using 4× downsampled blur for local adaptive threshold!).

---

## 2. Phase B Experiment Plan ("One Big Shot")

We will:
1. Build **`tools/fx_harsh.py`** (keeping `tools/fx.py` untouched!) covering:
   - `contest+light_mono` (pure 0–5% ambient 7-color RGB LED!)
   - `contest+white+glare+light_strong` (combined white base + glare + strong colored bulb!)
   - `contest+flare` (bulb-in-frame veiling flare + clipped hot orb + colored light)
   - `contest+rolling` (two-color rolling-shutter split frame)
   - `contest+awb_lag` (webcam AWB lag overshoot)
   - `contest+wood+hand+clip` (textured wood desk + hand overlapping corner + edge-clipped card)
   - `contest+dim+glare+shadow` (very low light + ISO noise + glare + shadow)
2. Build **compact 3-channel RGB Golden Boards (`T_R, T_G, T_B`) + Gradient Golden Board (`T_edge`) + RGB Part Templates (`P_R, P_G, P_B`)** strictly from **VisA `train`** good boards (`visa.items("train")`, **never touching `test`**!).
3. Cache OWLv2 detections **once under one `gpulock.py gemini` batch** across all benchmark splits (practice `clean`, `contest`, `contest+light_mild`, `contest+light_strong`, `contest+light_mono`, `contest+white+glare+shadow`, `contest+white+glare+light_strong`, `contest+harsh_mix` covering flare/rolling/awb_lag/wood+hand+clip/dim) — both for baseline `light_fix` AND for our upgraded `spatial_light_fix` `my_preprocess`!
4. Run **`scratch/big_shot.py`** on CPU in seconds to ablate our top ~12 switchable techniques individually (`+1`) and in combinations (`stack` / `LOO`), measuring:
   - Accuracy on every benchmark
   - **`NG -> OK`** on every benchmark (hard gate = 0!)
   - Median & Max `my_filter` latency (ms)
   - Continuous-mode 10-card cycling-bulb simulation (`sim_continuous.py`)!
5. Assemble ONLY verified winners into `candidates/<name>/`, verify ALL gates through official `tools/stress.py` (including one final VisA `train` `clean` run under `gpulock.py`), pack `.json`, and deliver `REPORT.md` + `CANDIDATE_READY.md`.
