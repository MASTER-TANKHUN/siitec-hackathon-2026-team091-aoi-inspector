# Astra 6.3 · 091 อะไรนะ · วิธีตรวจชิ้นส่วนเมื่อไฟเปลี่ยนสี

**Phase A · 12 Dec 2026 · ข้อเสนอสำหรับ Master T**  
**อ่านภาพจากแท่น 14:35 ใหม่แล้ว** การ์ด 20 ใบ มีรูปการ์ด 05 ซ้ำอีกหนึ่งรูป ใช้ 20 ใบวัดผลหลัก แยกรูปซ้ำไว้ดูความสม่ำเสมอ  
ภาพจริงชี้ว่าควรหาตำแหน่งชิ้นส่วนจากขอบแผ่นวงจรและรูยึด โดยเฉพาะ IR ที่ตำแหน่งคลาดได้เกินครึ่งความกว้างของช่อง LED  
ลองให้ OWLv2 ดูเฉพาะกรอบภาพพิมพ์ในรอบเดียว และตรวจซ้ำว่ามีรอยบัดกรีของช่องว่างหรือไม่ ถ้าแสงเปลี่ยนกลางเฟรม ให้ตรวจลายตะแกรงตามแถวกล้องด้วย  
ขั้นนี้วัดพิกเซลด้วย CPU เท่านั้น ยังไม่มีผล v7 หรือการรัน OWLv2 และ GPU ดูงบเวลาและเงื่อนไขหยุดใน [แผนการทดลอง](PLAN.md)

## What the evidence changes

- **Two views can disagree for different reasons.** In `entry/script.py` lines 556–646 a missing OWL box still allows a full-image search. The default, strict, tight and low-saturation searches all depend on blue. The two-channel board score uses equal parts grey and blue-opponent correlation, with aspect and flip penalties. A box alone cannot establish a usable pose. At lines 673–744 one weak site is sufficient for NG. The camera polygons already include the flip, inverse affine and inverse perspective transforms.
- **The backup is a useful control.** `ref_v5b/script.py` and `../ENTRY_v5b_both/script.py` have the same SHA-256 (prefix `ED1C36E2490B`). The full diff from v5 adds `pick_view` and routes the decision through it. Among usable views it prefers any NG, even when the two poses differ. It still sends just the fixed view to OWL. Both prompt files have the same three board phrases.
- **Baselines reported by the team.** [Team status](../READY.md), [lighting notes](../neon/FROM_CLAUDE.md) and [Gemini's log](../neon/results.jsonl) give 135/140 with one false green for both on strong light. Mild was 140/140 vs 137/140. The phone crops were 21/25 with two false greens vs 23/25 with none. The log's older `ENTRY_v6_both` name refers to the two-view experiment. On strong light its recorded filter median was 187.1 ms vs 119.8 ms for entry. Report medians by mode. A normal-light average can hide the slowest condition.
- **A trap in the app.** [Brain](../round2_official/siitec_app.py) lines 922–976, 1031–1059 and 1387–1417 show that Run compiles a fresh namespace. Snap requests one newest frame after the press and resets command deduplication. It does **not** clear script globals. Changing mode clears the displayed boxes but also leaves globals alive. The four callbacks receive no mode flag. [stress.py](tools/stress.py) resets history on each picture. In v5 two same-family cards aligned within the 50 px Manhattan gate and processed less than 2 s apart can share a vote. A tie keeps the earlier insertion. A 0.7 s hold usually expires before the next Arc result. Also, `VOTE=1` alone leaves `history[-0:]`, the whole list.
- **Comparison boundary.** I read all 31 [Gemini ideas](../neon/IDEAS.md) and rechecked [v6_neon](../neon/candidates/v6_neon/script.py) after the rig files arrived. This candidate uses spatial correction before OWL, a dual raw veto, seven votes and a longer hold. Its detector inputs need separate hashes. The [log](../neon/results.jsonl) includes 139/140 strong with zero escapes and 71/80 on `contest+white+real_spot` for versions labelled v6_neon. The candidate file has changed since earlier runs. Require a frozen, same-input comparison before crediting a delta. No Neon ready file or report was present at this review.

## Inspection record · CPU only

I inspected the 25 team photos, two venue views, six bulb photographs, the room clip and the 20 digital practice pictures. Wide views of cards were reduced and blurred. Detail views were confined to the PCB and photo interior. No printed answer was read. The tilted pair on wood shows how two real PCBs can occupy one frame. The distant single card loses small pad detail. The lamp photographs show coloured rims around bright centres, a partly hidden source, and a nearly neutral example. A white core alone cannot identify the step.

### What is actually visible in the two misses

**43300_0** has four visible mounting holes, a fine perimeter, a central package and two exposed outer footprints. The printed mat has turned blue too. **43301_0** is an unusually useful neighbour with almost the same pose. In both, essentially the entire sampled mat passes the first loose blue predicate. That predicate by itself cannot explain the different final outcomes. Compare the selected crop, top board, connected region, flip, raw and corrected scores and individual IC decisions. Try the hole geometry in rank 3 if the board was merged with the mat. If the pose was right, inspect the pad evidence in rank 2. Lowering the match cutoff would hide the distinction.

**S__4628485_0** shows the hand and dark phone above and to the right of the card. The four corners, pin row and all three IC *sites* are visible. The two outer packages are absent. The orientation is reversed relative to 43300. The phone case also passes the broad blue predicate. First check whether the rig crop followed the phone, whether the component search leaked outside the PCB, or whether the correct rectangle got the wrong flip. A competing phone rectangle should lose to four holes plus a verified PCB interior. A finger actually covering a footprint is a separate experiment. Never infer a hidden good part from the adjacent hand.

The existing [Neon cache](../neon/scratch/owl_cache/index.json) has top `dets_v5` scores of 0.209, 0.137 and 0.344 for 43300, 43301 and S__4628485 respectively. Those boxes fall on the boards in **full images resized to a long side of 640**. [Its generator](../neon/scratch/cache_owl.py) uses autocast on XPU and a 22-photo list. Those observations cannot identify the failed stage in Claude's 25 rig crops. No cached Neon verdict enters our comparison.

### Reproducible pixel notes

These are descriptive readings from the source JPEGs, before resizing, white balance, morphology or inference. Coordinates are for reviewing the photographs only. They must never enter an application or a test-time lookup. The in-memory inspection used `python -B -X utf8 -`, OpenCV 5.0.0 with OpenCL disabled. The table is the log of the sampled polygons in source pixels. RGB and HSV are channel medians. The last column is the fraction matching the initial inclusive HSV box in line 105, rounded to 0.1 percentage point.

| Source and region | Vertices clockwise from upper left | RGB | HSV | In range |
|---|---|---|---|---|
| 43300 board | 410,678 / 660,617 / 686,722 / 432,784 | 49 89 188 | 112 182 188 | 100.0% |
| 43300 mat | 423,635 / 629,585 / 634,604 / 428,654 | 59 66 125 | 117 141 125 | 100.0% |
| 43301 mat | 425,630 / 629,582 / 634,601 / 429,650 | 64 74 129 | 116 134 129 | 100.0% |
| S__4628485 board | 220,701 / 517,611 / 550,736 / 242,824 | 49 104 233 | 111 192 233 | 100.0% |
| S__4628485 mat | 237,651 / 479,576 / 485,598 / 241,673 | 59 69 119 | 114 126 119 | 100.0% |
| S__4628485 case | 765,661 / 869,661 / 869,749 / 765,749 | 23 31 47 | 110 130 47 | 100.0% |
| 43295 unlit mat | 440,673 / 608,632 / 612,648 / 444,688 | 74 83 93 | 105 52 93 | 98.0% |

```python
# Reproduce each row with the corresponding decoded BGR photo and vertex list.
mask = cv2.fillConvexPoly(np.zeros(a.shape[:2], np.uint8), np.int32(vertices), 1)
bgr = a[mask > 0]
hsv = cv2.cvtColor(bgr[:, None, :], cv2.COLOR_BGR2HSV)
print(np.median(bgr, 0)[::-1], np.median(hsv[:, 0], 0),
      round(100 * (cv2.inRange(hsv, (85,32,30), (128,255,255)) > 0).mean(), 1))
```

### A cycle short enough to fool a vote

From `818741719.929681.mp4` I read 220 frames at a reported 29.98 fps with `cv2.VideoCapture` using FFmpeg and hardware acceleration disabled. On the clearly visible late segment, I recorded the dominant median rim channel and decoder timestamps. Reproduce by scanning zero-based frames 152–212, taking the maximum of a 15×15 box-blurred greyscale image inside `a[496:711,65:237]`, then the median RGB of pixels 16–25 px from that centre. Those inspection dimensions cover the visible bulb rim and avoid its clipped centre.

| First frame of step | 156 | 165 | 175 | 185 | 194 | 204 |
|---|---:|---:|---:|---:|---:|---:|
| Timestamp in ms | 5203 | 5503 | 5838 | 6172 | 6472 | 6805 |
| Strongest rim channel | R | G | B | R | G | B |

R to R took 969 ms, G to G 969 ms and B to B 967 ms. At exactly 1.000 s per decision, a 0.969 s repeat advances only 31 ms per sample through that cycle. Several successive frames may share a colour. This is [temporal aliasing](https://www.analog.com/en/resources/technical-articles/2022/07/16/09/20/basics-of-bandlimited-sampling-and-aliasing.html). This short stretch does not establish the complete programme. Include a separate white step as briefed, and test a run with no helpful white frame.

## 14:35 rig audit · what could actually change the decision

**Scope and reproducibility.** The [label file](../real_photos/rig_20261212_1435_normal/labels.json) has 20 different card IDs across `shot_001`–`shot_020`, 8 OK and 12 NG at 640×480. The extra `05_OK_1.jpg` and `shot_001.jpg` have distinct SHA-256 prefixes AB69D9D98E3E and D2789EE6CBBB but the same ground truth, card 05. Keep that exposure as a repeatability control. There was no 14:49 capture directory at inspection. The [index](../real_photos/sim_bulb_rig_20261212_1435/index.csv) has 147 distinct JPEGs with matching source labels. Main comparisons use 20 real normals and their 140 simulated variants. Of the 140, 90 have bulb geometry, 50 spot, 64 previous-colour camera gains, 19 split flags (17 actual colour changes), 10 haze and 2 a visible bulb. These are repeated measurements. None is a new webcam shot under the organizer's bulb.

**Input check.** CPU-only log from `python -B -X utf8 -` with OpenCL disabled. SHA-256 prefixes for labels, index and [light_sim.py](../real_photos/light_sim.py) are 66922466C6ED, 042EB2F174FA and 6DA3C8417A05. Only the pure light simulator was called. Recreate each RGB array from its decoded original via `attack(base, colour, np.random.default_rng(1000 + 7*pi + ci))`, zero-based sorted label keys including the extra first, then red, green, blue, yellow, cyan, magenta, white. [The team's runner](../real_photos/run_rig_light.py) consumes that RAM result after its internal JPEG step. I compared the decoded archive to that result. All 147 differed, consistent with another JPEG encoding. The median per-image mean absolute channel difference was 0.378 on 0–255. Median fraction of pixels with any changed channel was 34.1% (range 5.3–57.6%). Keep the two hashes separate. A change in pixel value alone says nothing about a verdict.

### A stable photograph can still contain a moving board

On each image, convert to grey, Gaussian 5×5 with automatic sigma, inverse Otsu, largest external contour, convex hull and `approxPolyDP` at 2% of hull perimeter. Order corners by extrema of x+y and x−y. That simple inspection procedure gave four points on all 20 normals. The median of the opposing-edge means was 318.5 × 225.3 px. The median vertex centroid was (275.9, 182.6), about 44 px left and 57 px above the image centre. Area was 22.3–24.2% of the frame. Top-edge roll ranged from −22.9° to +9.2°. Bottom/top length was 1.055–1.090, above the existing 1.045 perspective trigger **if** this quad reaches that test. A tight axis-aligned crop has a 324–386 px long side, giving a potential 640/long-side scale factor of 1.66–1.98 under fixed input normalization. It adds no optical detail.

Repeating extraction independently on the 140 RAM simulations gave 140 four-corner polygons. Intersection over union against the normal polygon had median 0.9964 and minimum 0.9874. The largest corner shift in a frame had median 1.0 px and maximum 2.83 px. This is strong support for trying the photograph as a crop on this rig. The renderer holds the geometry fixed. Hands, wood, motion and a second sheet remain untested by this check. In shot 003 the upper edge itself deviates by about 16 px in the central strip after corner alignment (range of first grey ≤ Otsu threshold in columns 130–189 of the nearest-neighbour 320×240 mask). A four-corner fit cannot establish registration at the part.

**Board motion within the print.** Map the photograph corners to (0,0), (320,0), (320,240), (0,240). Mark the PCB corners on a 10 px inspection grid. For each held-out print, project the usual normalized sites once from its marked corners and once from the coordinate-wise median corners of the remaining prints in that family. Assume family and orientation known, with 001, 004, 005, 011, 012 and 019 reversed. Measure Euclidean distance over sites. The estimate is optimistic about family selection and sensitive to hand marking. It measures the error of assuming fixed layout, without fitting a detector.

| Family | Prints | Median PCB size in aligned pixels | Median / worst projected site displacement |
|---|---:|---:|---:|
| HC front | 8 | 252.8 × 115.0 | 2.4 / 4.7 px |
| HC back | 2 | 249.0 × 116.0 | 3.0 / 3.8 px |
| FC-75 | 6 | 240.8 × 189.5 | 2.5 / 3.5 px |
| IR | 4 | 178.5 × 83.5 | 15.7 / 25.6 px |

The nominal sites used here are front x ∈ {0.215,0.785} at y 0.54, back (0.095,0.52), (0.49,0.62), (0.875,0.55), USB (0.085,0.53), IR (0.51,0.71), (1.14,0.24), (1.14,0.76). Reverse both coordinates on a flip. The worst IR error exceeds half of a roughly 39 px LED zone. In a direct second check, orient LEDs right, inspect `[54:203,10:310]` enlarged 2× by nearest neighbour and mark the hole, pot site and centre of the four LED pads. Review marks for shots 004, 011, 014 and 016 in order, in **display** pixels, are below. They are excluded from runtime.

| Mark | 004 | 011 | 014 | 016 |
|---|---|---|---|---|
| Hole | 187,119 | 158,122 | 193,165 | 183,148 |
| Pot or empty site | 287,153 | 265,160 | 298,200 | 285,179 |
| Pad bank | 433,118 | 413,115 | 442,162 | 432,144 |

Predict each target as the median of the other three positions. Repeat with the current hole plus the median of the other three target-minus-hole offsets. Divide errors by two. Pot median/worst went from **13.8/21.0 to 2.5/3.2 px** and pad-bank centre from **15.3/22.6 to 1.3/3.6 px**. Four manual examples warrant a translation check. They do not establish automatic hole detection. Use only aggregate good-board geometry in a build, never these coordinates. Do not use a part that may be absent to fix the pose.

### The second view is unavailable on 125 of 140 simulated inputs

Let `spread(v) = max(v) / min(v)`. For the global statistic G use the exact v5 4-pixel sampling stride and the mean RGB among samples with channel sum at or above its 97th percentile. On the 20 normal originals G ranges from 1.007 to 1.025 (repeat 1.031). No selected sample is inside the eroded photograph. A small lower-left desk patch alone (x < 74, 342 ≤ y < 416) supplies 14.4–56.1% of these bright samples. This is a location audit, never a proposed desk coordinate.

For a paired check, fill the normal photograph quadrilateral, erode it by 15×15 and keep pixels with **all** normal channels in [30,200] and lit channels in [15,249]. These inspection ranges guard against black and saturation. Apply `spread` to the three channel-wise medians of the same-pixel ratio lit/normal. Call this statistic M. Q is the largest of the four such ratios in quadrants split on the original x and y axes through the quad centroid. The smallest retained sample has 39,728 pixels and the smallest quadrant 5,651. Repeat M on just the manually marked PCB projected back to native pixels with rounded corners and the same erosion (minimum 7,556 samples). The matched normal is available **only for this audit**. Camera encoding, haze, blur and clipping limit the interpretation.

| Region or source | Views | G ≥ 1.25 | Region ≥ 1.25 | Region only | Global only |
|---|---:|---:|---:|---:|---:|
| RAM, M, bulb | 90 | 7 | 39 | 32 | 0 |
| RAM, M, spot | 50 | 8 | 3 | 1 | 6 |
| RAM, M, all | 140 | 15 | 42 | 33 | 6 |
| RAM, Q, all | 140 | 15 | 70 | 57 | 2 |
| RAM, PCB alone | 140 | 15 | 40 | **31** | 6 |
| Archived JPEG, M, all | 140 | 15 | 42 | 32 | 5 |

The 31 PCB-only cases include 10 front, 3 back, 7 IR and 11 USB views. For shot 019 magenta, G = 1.243 and PCB spread = 2.013. For shot 002 green the pair is 1.156 and 1.488. Conversely, shot 003 cyan has G = 1.455 and M = 1.145. Saturation needs its own flag. Shot 016 white has G = 1.000 with a clipped white reference but M = 1.327. In shot 003 white M = 1.018 yet 23.6% of the photograph interior has a channel ≥250. **These are disagreements between measurements, not counts of wrong answers.** The cutoff 1.25 is the shipped constant, used as a ruler here. Avoid treating either ratio as ground-truth illumination or lowering the global cutoff.

In [v5b](ref_v5b/script.py), `fixed is image` collapses the two-view rule to one view. That happens in 125/140 RAM views. Only the other 15 can benefit from adjudicating a raw/fixed disagreement or sharing a transform. Even the identical global counts for RAM and archive hide two trigger changes. From JPEG to RAM, 009 magenta moves 1.24893 → 1.25286 and 018 cyan moves 1.25252 → 1.23876. All 147 metadata rows agree with the regenerated parameters. Hash the RGB actually passed to the app.

**Consequence for the shortlist.** Run the part and pose witnesses even when the image is unchanged. Compare evidence on the *same sensor row* between the pad interior, its flanks and continuing board traces. A smooth multiplicative channel gain preserves local intensity ordering unless values clip. When the bright pad and dark trace both saturate, record lost support. Hold the global correction fixed in the first comparison. Separate localization failures from cases with a valid pose but no readable structure.

### Mesh, a split exposure, and a counterexample

On eight front prints the visually vacant sides in screen order were 003 both, 006 right, 008 left, 012 left and 020 left. That gives 6 vacant and 10 occupied sites. On the aligned 320×240 grey images, use nominal disc centres, radius R = 0.165 of mean PCB width and bands bounded by 0.50, 0.80 and 1.02 R. Count quadrants whose middle median is strictly darker than both neighbours. Counts for 0/1/2 supporting quadrants were 4/1/1 for vacant and 5/4/1 for occupied. **No disc of either kind had a majority.** Drop the proposed annulus test.

For a check without interpolation, project native pixel centres into the aligned photograph. Keep pixels within 0.50 R, convert the original to grey and calculate both the interquartile range (P75−P25) of all selected pixels and the median of the individual **original camera row** ranges. Use the same masks on each simulated dose. The table shows minimum, median and maximum for direct simulator inputs and normal originals.

| Sites | Pooled grey IQR | Median within-row IQR |
|---|---|---|
| Normal, vacant × 6 | 3 / 4 / 16 | 2.5 / 4 / 14.5 |
| Normal, occupied × 10 | 23 / 26.5 / 43 | 15 / 20.69 / 31 |
| Simulated, vacant × 42 | 0 / 5 / 24 | 0 / 4 / 16 |
| Simulated, occupied × 70 | 23 / 29.63 / 48 | 13.63 / 22 / 36 |

In [003 blue](../real_photos/sim_bulb_rig_20261212_1435/shot_003_12_NG_blue.jpg) a yellow-to-blue boundary crosses the empty openings. The right opening's pooled range goes **4 → 24**, compared with **4 → 4.75** along rows (4.25 in the archived JPEG). On the four single-vacancy prints both IQR measures were lower on the vacant side in 4/4 normal and 28/28 RAM comparisons. This is four independent prints. Vacant 012 can have more row variation than intact 018 under another light. A standalone cutoff or a rule that always rejects the quieter disc is unsafe.

**Countercheck closer to the code.** Compute `100 × mean(abs(Y − GaussianBlur(Y, σ=2))) / (mean(Y) + 1)` inside each native mask. Compare the usual two-dimensional blur to a horizontal-only blur. This proxy omits v5's rectification, illumination plane, recentering, rim normalization, template and pad penalty. On 003 right, normal → simulated blue is 0.405 → 1.027 in 2D and 0.329 → 0.379 horizontally. Both are much less dramatic than the pooled IQR suggests. On 006 normal the vacant right scores **5.05 vs 3.74** for the intact left in 2D, also **2.54 vs 2.11** horizontally. Both blur measures order just 3/4 normals and 21/28 lit pairs correctly. Therefore use row IQR as a cross-check on fragile texture passes. Require separate shape or vacancy evidence. The example does not prove the existing grille rule ever misclassified 003. Inspect the actual `max(mu, tex/9, tex_n/5.5)` branch, its caps and white-pad penalty after approval.

### A score discrepancy worth checking before any leaderboard

Both [normal](../real_photos/run_rig.py) and [lit](../real_photos/run_rig_light.py) runners derive red credit from `(got == "ok") == (exp == "ok")`. [verdict](../round2_work/run_app.py) returns `none` on black RGB. In v5 an empty detection sends `LED R 0` and `RGB 0 0 0`. On an NG sheet the proxy awards 2 instead of 0. On an OK sheet it awards 0 instead of 2 under literal bit scoring. If the only discrepancies are these all-off cases, correct the proxy total by `+2 × #OK→off − 2 × #NG→off`. A wrong red bit with correct RGB also requires independent credit. Log the actual pair, and show a zero-credit-for-blank sensitivity total. No adjustment to another team's score is justified without the trace. A partial progress count cannot determine escapes or final points.

## Ranked techniques

Priority balances damage from false green, first-frame points, ease of explanation and time on Arc. **Costs are planning budgets** pending measurement. They are incremental at 640×480, in milliseconds per affected frame and approximate added Python lines. A few scalar comparisons get a sub-ms budget, a small ROI a few ms, a full extra image pass tens of ms. Offline work is marked explicitly. The prompt budget is an acceptance limit. Each overlap refers to the numbered Neon catalogue.

### 1 · W · Ask OWLv2 for parts in one pass, including a crop control

Compare the full frame with one unscaled crop around a verified dark photograph. Mask the exterior. Return the crop offset through the [app contract](../round2_official/siitec_app.py) so the filter still sees native pixels. If uncertain, choose the full frame before the call. A clipped crop can lose the external LEDs or a second board. Compare lost boards and gains by site size. Allow 1–4 ms and 35 lines for the crop inside the same total latency limit. Append one English phrase each for mesh, IC, micro-USB, trimpot and IR LED. Associate returned boxes to the projected site polygons. This gives a second observation when glare makes a pixel test positive. [OWLv2](https://proceedings.neurips.cc/paper_files/paper/2023/hash/e6d58fc68c0f3c36ae6e0e64478a69c0-Abstract-Conference.html) supports open-vocabulary localization. Its performance on tiny printed parts under RGB light is unknown. In a conflict, count uniquely supported intact sites outside the disputed site to choose between plausible NG poses. A silent detector is neutral. No box alone can clear NG. Measure occupied vs vacant hits, displaced controls, changed RGB outcomes, lost board boxes and paired latency. A whole sensor box can cover a missing mesh. **Budget** ≤50 ms added to the model call plus 1 ms CPU, 55 lines. **Overlap** partial with 30, which varies board synonyms only.

### 2 · F · Look for the footprint left when a part is gone

A missing part can expose positive evidence. On FC-75 seek exposed paired dark vias *and* isolated pad islands inside the USB shell footprint. On the IR board check for a pair of uncovered solder contacts with a background corridor continuing beyond them. On the back seek the open central strip between two pad banks without relying on shiny pin counts. In the printed practice pictures these structures distinguish vacancies from a smooth reflection. Require both cues on the same aligned site. A valid vacancy can veto green. Measure caught false greens vs newly rejected good sites, including blur. Genuine solder joints or low resolution can mimic a gap. **Budget** 1–4 ms, 70 lines. **Overlap** partial with 3 and 9. This searches for exposed structures inside the footprint, independent of glare brightness and IC darkness.

### 3 · H · Use the PCB's mounting holes as registration marks

If standard localization fails, pair the thin PCB perimeter lines with four small ring centres near the corners on HC-SR04 or FC-75. Seed from the OWL area or intersected perimeter lines if its box is absent. Use the family hole offsets measured on aligned good boards, estimate a [planar homography](https://docs.opencv.org/4.5.5/d1/de0/tutorial_py_feature_homography.html) and verify independently on internal layout and edges. Four fitted points always fit, so their own residual is useless. Try both orientations. Keep the existing match floor. Count recovered 43300 and phone cases by stage, false boards on empty desks and worsened poses. Small or hidden holes fail. On IR a single mounting hole corrects translation only. Use the long edges for scale and direction, check the pin end and an independent chip, then inspect the pot and terminals. Reject ambiguous flips. Track displacement as a fraction of the target width and losses of visible external LEDs. **Budget** 4–12 ms on fallback, 115 lines. **Overlap** partial with 6 and 31. The anchors are on the PCB itself, independent of its blue area or the paper border.

### 4 · S · Make the LED decision independent of the previous sheet

Bypass the vote, hold and last-good return together. Compute both LED commands from current evidence. Retain timing only for diagnosis. This removes a stale green even when two shots share a centre, board family and time window. It works without a mode signal. Compare isolated snapshots, rapid presses, live swaps and unchanged cards at decision numbers 1, 2 and 3. Count extra flicker and stale green separately. A poor single frame may blink off. **Budget** <0.1 ms, about 10 lines with old logic removed. **Overlap** partial with 7 and 29. Test zero label memory against their longer vote.

### 5 · G · Check mesh texture along the sensor rows

A colour boundary can create strong texture across a vacant disc. Keep the original camera rows when sampling its inner half-radius. Compare horizontal texture with the other disc and the expected intact shape. A broad jump shared by unrelated pixels on the same rows is suspect. Flag a texture-only pass for review when within-row IQR and the intact template disagree with it. Horizontal filtering alone also failed on 006. Require independent evidence to call a vacancy. Check one-open, two-open and two-intact pairs, especially shots 003 and 012. A real pattern can run horizontally, both sites may be empty, and saturated rows can lose detail. Count correct texture passes lost as well as caught escapes. **Budget** 1–3 ms for disputed fronts, 50 lines. **Overlap** partial with 8 and rolling-shutter tests. This asks if the very pixels used to certify mesh are still textured within a readout row. The old radial trough failed the normal-photo check above and is retired.

### 6 · L · Replay measured side lighting and the lamp clock

Place an off-axis source beside the card. Add one channel to the room term using [cosine and inverse-square falloff](https://www.cs.toronto.edu/~jepson/csc2503/readings/Lighting.pdf), then apply global lagged gains, exposure and the camera chain. Render the same poses in R/G/B/white pairs at phone strength and stress strength. Replay the observed short RGB cycle on a clock. Measure residuals against all nine phone-lit desk ratios, false greens per colour, and worst first-three score across starting phases. The phone, paper and bulb are different devices and materials. **Budget** 0 live, 30–90 ms offline, 105 lines. **Overlap** partial with Gemini's spot and AWB tests. The independent controls are paired amplitudes, same-pose dose response and the measured repeating phases.

### 7 · C · Resolve contradictory views one site at a time

When raw and fixed disagree, pair their polygons before using evidence. A chip box on U2 cannot explain an empty U1. A positive OWL box can challenge an isolated NG only if the intact template also wins at that site, the competing NG pose fails independent registration and no exposed footprint survives. Require every site to pass on the independently validated pose. Otherwise keep a credible NG or return unreadable. Test the three mild false alarms, the phone false greens and all new NG→OK. Correlated errors in both witnesses are possible. Disable this override on any false green. **Budget** 1–3 ms after both views, 40 lines. **Overlap** partial with 28. This is spatial adjudication of an existing disagreement.

### 8 · R · Reuse one verified pose on the second view

A diagonal gain changes pixels but leaves coordinates fixed. Localize on the fixed view, then warp raw through the same transform and recompute its own zone statistics. Use the original two searches only on poor registration, conflicting orientation or failed identity checks. Share a preprocessed image only on exact current-frame equality. Measure median and p95 by cast, fallback count and verdict changes against full v5b. A wrong shared pose correlates errors. This alone might not get a slow first search below 100 ms. **Budget** 4–15 ms for the second crop when reused, 45 lines. **Overlap** same core reuse as the current Neon `_dual_raw_veto`. The independent part of R is the invalid-support check and fallback comparison with the *full* two-pose baseline. Treat reuse as an engineering control.

### 9 · Check the detector against displaced copies of the zones

For each expected site put an equal-area control on visible board material away from every target. Transform both together. Compare same-label hits at true and control positions, pairing within a frame. This [negative-control design](https://pubmed.ncbi.nlm.nih.gov/20335814/) reveals boxes that merely follow PCB context. Skip controls that cannot fit. Risk comes from unrelated real chips on other modules. **Budget** 0 live, 0.5 ms offline, 25 lines. **Overlap** none.

### 10 · Prevent a single detection from certifying several parts

Require a box centre inside its kind-specific polygon and nonzero area. Reject a box spanning two site centres. Assign remaining boxes one-to-one by largest intersection relative to union, then score. Use the tiny number of sites to enumerate alternatives. Log double counts removed and legitimate pairs lost. Adjacent LEDs can be merged by detector suppression. **Budget** <1 ms, 30 lines. **Overlap** none.

### 11 · Treat the detector's output limit as censoring

Compare the three original prompts against the joint set on identical input bytes. Log counts at the 20-per-label and 50-global limits, the last returned score and board survival. A crowded response can evict the board. Ignore silence as evidence of a vacancy. Dropping a label requires a new exact prompt cache. Measure truncated frames and end-to-end regressions. Counts alone cannot reveal suppressed boxes. **Budget** 0 live, <0.2 ms offline, 18 lines. **Overlap** none.

### 12 · Reconstruct command timing through a swap

Record capture, start of filtering, delivery and the previously latched LED state on one timeline. Inject a swap while an inference is still running. Score stale exposure both before and after the first new result. The app sends commands at completion even if the view has moved. A proxy clock cannot measure serial transport. **Budget** 0 live, <0.5 ms offline, 45 lines. **Overlap** partial with 7. This counts stale display time and in-flight decisions in addition to per-frame labels.

### 13 · Separate defect confidence from colour selection

Score the two commands independently. When two credible NG explanations disagree, keep red on and choose the better supported family by verified geometry and intact anchors. This preserves the shared two points. Log wrong-colour NG separately from false green and no board. A bad initial board family can still cost two points. **Budget** <0.1 ms, 15 lines. **Overlap** partial with 28. The rule and scoring matrix below specify how to choose.

### 14 · Require real source pixels at every site

Map a valid-pixel mask through the same perspective and affine transforms with constant-zero borders. A USB edge extends to x = −0.05 and IR LEDs to x = 1.25 in board units. The current replicated crop can invent support beyond the image. Measure false greens versus lost readable positives as the card slides out. Small clipping at an irrelevant corner should not block an intact core. **Budget** 0.3–1 ms, 22 lines. **Overlap** partial with 24. The proposal verifies sampling support after the warps.

### 15 · Check the IC lead rows for an uninterrupted body

Trace short perpendicular cross-sections between the two pin banks. Ask whether many adjacent traces cross the same pair of body edges or continue through an exposed strip. [Line segments](https://www.ipol.im/pub/art/2012/gjmr-lsd/) provide a geometric test of enclosure. Measure U1, U2 and U3 individually on good boards and bare pads. Tiny prints merge neighbouring pins. **Budget** 1–3 ms, 36 lines. **Overlap** partial with 9. Uses opposing lead geometry to locate the package body.

### 16 · Start the LED test from the solder end

On IR trace each pair of leads from the PCB edge into the corresponding external zone and look for a closed lens end. A second box may belong to its neighbour. Count broken paths on both good lenses and false connections on the vacant one. A clear curved lens can disappear against the mat. **Budget** 1–3 ms, 35 lines. **Overlap** partial with 3. Measures physical connection across the board boundary.

### 17 · Test whether the trimpot covers its three contacts

Look for a triangle of exposed contacts and wire ends in the slot occupied by the adjustment body on a good board, visible in practice 20. Match the triangle up to pose and scale. Record false triangle matches on intact screw heads, as well as missed vacancies. Fine wire printing may vanish at distance. **Budget** 1–2 ms, 26 lines. **Overlap** partial with 9. Detects the footprint revealed by removal.

### 18 · Probe OWL with a positive description of empty pads

A later prompt set could add `[pads]` with `exposed solder pads on a circuit board`. Keep it a positive heading. A minus-prefixed prompt suppresses all classes in the app. Require local footprint support. Compare detection on exposed and normally visible pads in healthy modules. Context hallucination and extra detections could swamp the useful results. **Budget** ≤50 ms joint prompt allowance, 12 lines plus one phrase. **Overlap** none. Deferred to avoid another batch.

### 19 · Check that a mesh query means mesh

In a later comparison give the round sensor body and its mesh distinct positive labels. Check whether the first remains localized when the second vanishes on an open transducer. Log the within-frame difference on intact, one-open and both-open boards. Box scores across labels may be incomparable. No ratio becomes a probability. **Budget** ≤50 ms joint prompt allowance, 18 lines plus one phrase. **Overlap** partial with 30. It asks which physical substructure the model sees.

### 20 · Remove the inspected zone from pose selection

Rescore plausible orientations after masking the disputed site's projected cells in both halves of the 32×12 reference. Re-centre and normalize the remaining cells. The defect then has less influence over the pose used to inspect it. Count flip changes improving independent anchor agreement and lost OKs. A symmetric board may become ambiguous. **Budget** 0.5–2 ms, 25 lines. **Overlap** partial with 27. Uses held-out cells instead of extending the template.

### 21 · Challenge a proposed vacancy with a known-good twin

Offline only, render a healthy and a deficient practice board of the same family at identical scale, lighting, noise and glare coordinates. Compare the *change* in witnessed sites after matching pose. If both trigger the same vacancy rule the cue is probably responding to the attack. Different prints still have nuisance differences. **Budget** 0 live, 30–90 ms per synthetic frame plus an uncached call if needed, 28 lines. **Overlap** partial with 3. The key is the matched counterexample.

### 22 · Test invariance to an adjacent object

Keep PCB pixels fixed and place a dark blue rectangle first beside the card, then over a paper corner, then over a required site. Measure which step changes the crop, pose, LED or valid-site flag. This separates a distractor from missing information. A synthetic rectangle is simpler than an actual phone. **Budget** 0 live, 1–4 ms offline plus any fresh inference, 22 lines. **Overlap** partial with 23. No skin model is used.

### 23 · Check the framing step independently

Compare the official full-photo framing transform with a reviewer-marked board-only crop as an offline diagnosis on failures. Identify which one moved, the crop or the downstream verdict. Preserve the official crop in every reported gate. A hand crop is an optimistic bound and cannot be deployed. **Budget** 0 live, 1–3 ms offline plus one call per new crop, 20 lines. **Overlap** none.

### 24 · Give the judge a traceable decision

Draw the evaluated PCB, one disputed site and the actual red/RGB commands with a compact source legend. Store the evaluated thumbnail or polygon evidence in the result, never recompute a verdict in the drawing thread. Compare overlay vs command on moving and empty frames, and check draw time. A convincing but stale overlay is worse than no polygon. **Budget** 0.4–1.5 ms per draw, 32 lines. **Overlap** partial with 20. The primary display is decision provenance and age.

### 25 · Count wins by original card

For each competitor count paired fixes and breaks, then sum changes **within each of the 20 originals**. Report how many originals improve, tie or worsen and a [paired sign test](https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/signtest.htm) as a descriptive check. A dozen correlated views of one card cannot establish generality. Few informative cards give very little power. **Budget** 0 live, <0.1 ms amortized offline, 18 lines. **Overlap** none.

## Decisions the Arduino can actually show

For a sheet, score `2 × [red correct] + 2 × [RGB correct]` from the commands. The no-board action sends both lights off. Its partial credit on OK follows literal bit scoring. Also show a conservative sensitivity column giving blank output zero if the judge treats it as a non-answer.

| Sheet | Green / red off | Right NG colour / red on | Other NG colour / red on | All off |
|---|---:|---:|---:|---:|
| OK | 4 | — | 0 | 2 |
| NG | 0 | 4 | 2 | 0 |

By [maximum expected utility](https://inst.eecs.berkeley.edu/~cs188/textbook/vpis/decision-networks.html), conditional on a real sheet, let p be the probability of OK and qᵢ the probability of NG family i among **all sheets** (including OK). Then green earns 4p in expectation, NG i earns 2(1−p)+2qᵢ and off earns 2p. Pick the largest qᵢ among NG actions. Green beats that action only when 3p > 1+max(qᵢ). With one possible defect family this reduces to p > ½. This explains the two outputs. [Detector confidence needs calibration](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w20/Kuppers_Multivariate_Confidence_Calibration_for_Object_Detection_CVPRW_2020_paper.pdf), so plugging in an OWL score or a template correlation would be unjustified.

**Operational rule for snapshot.** Decide on this image. No valid board means off. With a verified family, an observed vacancy triggers red plus the family colour. All required sites must be visible and pass for green. Resolve conflicts by independent pose checks and evidence on the disputed site. If no reliable decision remains, send off and indicate unreadable. Report every such loss. Never turn ambiguity alone into a guessed defect.

**Operational rule for continuous.** Apply the same current-frame rule immediately on decision 1. Re-evaluate on decisions 2 and 3, without inheriting a previous green. A visible vacancy on a readable board can decide NG even if another site is obscured. If the board disappears, send off on that result. Measure the unavoidable interval until the first new result separately from any extra stale result. Same-family swaps and short snapshot gaps are indistinguishable through the callbacks, so both paths can ship together. No waiting for white.

## Five minutes with the judges

| Time | What the audience sees and hears |
|---|---|
| 0:00–0:35 | “ถ้ากล้องเห็นสีเดิมซ้ำสามครั้ง เรารอแสงขาวได้ไหม” Show the two red-onset timestamps. |
| 0:35–1:40 | One close view of shot 003 under simulated blue. Point to the colour boundary across two empty openings. Ask which lines come from metal and which came from the lamp. |
| 1:40–2:40 | Show one forward pass and one site enlarged. Explain the open-vocabulary boxes and the average good-board templates. Credit both and show only evidence the selected build actually used. |
| 2:40–3:45 | Swap two sheets of the same family at the same centre. Point to the first LED result. Explain the two points for red and the two for the colour. |
| 3:45–4:35 | Show paired fixes and new mistakes against v5/v5b, false greens, time per frame and how many distinct boards support the result. Distinguish simulated light from phone light. |
| 4:35–5:00 | Show one genuinely unreadable case. State what the system cannot see. Close with the decision from one image and the absence of new training. |

**One slide image** — [shot 003, blue simulation](../real_photos/sim_bulb_rig_20261212_1435/shot_003_12_NG_blue.jpg), PCB interior only. Caption “ไฟสลับสีกลางภาพ ทำให้ช่องว่างดูเหมือนมีลาย” and label it “กล้องจริง แสงจำลอง”. Mark the horizontal boundary and a single camera row across the right opening. Show pooled IQR 4 → 24 and row IQR 4 → 4.25 for the archive. Distinguish a measured visual trap from a model error. Only show detector boxes actually returned by the final build.

**Live display** — use `my_draw` on a same-size RGB copy. Show `U1 EMPTY`, `OWL HIT` or `NO BOX` only when appropriate, plus the actual command colour and a separate red indicator. Show a last-decision inset on moving live video. The app draws the processed view in snapshot and newer camera images in live mode, with empty answers. Avoid attaching old polygons to a new card. Clear stale evidence when `found=[]`. A match score is a similarity, never a percent probability.
