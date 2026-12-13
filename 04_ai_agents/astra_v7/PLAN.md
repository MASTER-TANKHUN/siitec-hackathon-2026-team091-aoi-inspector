# Astra · One experiment after “go”

**Phase A design only · 091 อะไรนะ · 12 Dec 2026**  
ยังไม่สร้างหรือรันสคริปต์ทดลอง ยังไม่มีผลของ v7 ใช้แผนนี้หลัง Master T พิมพ์ **go** เท่านั้น  
ใช้ภาพจริงจากแท่น 20 ใบ + รูปถ่ายซ้ำ 1 ภาพ และแสงจำลอง 140 + 7 ภาพ แยกรายงานภาพซ้ำ ชุด 14:49 ยังไม่มีไฟล์ตอนตรวจ  
ที่ 1 วินาทีต่อครั้ง งบ Arc **21–37 นาที** สำหรับ v5, v5b และแผน Astra รวม v6_neon ที่ต้องประมวลผลแยกแล้วประมาณ **39–54 นาที** บวก CPU **20–30 นาที** เวลาสร้างสคริปต์ เริ่มโมเดล รอคิว และตรวจ train รอบสุดท้ายคิดแยก

**Primary question.** Can a single app call find enough spatially specific evidence to reject a false green, without losing normal sheets or carrying a previous decision across a swap? [IDEAS.md](IDEAS.md) records the photo measurements, sources, decision logic and failure hypotheses. These are proposed budgets and stopping rules. No performance is claimed.

## One driver, one queued batch

After approval implement `scratch/big_shot.py` as the sole runnable experiment. The driver imports a pure, independently written renderer from `tools/fx_astra.py`. It has no CLI or model access. Keep `tools/fx.py` unchanged. Run from `final_kit_2/astra/`.

```powershell
python -B -X utf8 scratch/big_shot.py --stage prepare --seed 7
python -B -X utf8 scratch/big_shot.py --stage gpu --owner astra --seed 7
python -B -X utf8 scratch/big_shot.py --stage replay --seed 7
```

These are **planned** commands. The GPU stage must use the official [gpulock.py](../round2_work/gpulock.py) Python interface, with owner `astra`. The command-line wrapper normally appends to a sibling log. To respect the workspace boundary, redirect that module's `LOG` in this process alone to `astra/scratch/gpu_queue.log`, assert the existing shared `.gpu.lock` file is present, leave its path unchanged and enter `with gpulock.gpu_lock("astra", "big_shot"):` once. Only lock the existing file. Never create a second private lock or edit the shared helper. Fail closed if the shared lock is missing. Every later GPU verification must use the same queue. No GPU discovery, model import or inference before acquiring it. Release as soon as the last cache shard is committed, including on errors.

- **Prepare on CPU.** Restrict benchmark splits to practice in this batch, alongside the declared external camera captures and their simulations. Never enumerate VisA test. Freeze [v6_neon](../neon/candidates/v6_neon/), the two reference entries, the team simulator and source manifests by hash. Inspect its additions before executing, read in place and recheck hashes at the end. Generate the synthetic inputs once, annotate *evaluation-only* site occupancy/visibility from the digital and rig interiors, and freeze the manifest, geometry, controls and thresholds before scores. Use `common.TYPE` and `TRUTH` only in scoring. A sheet-level IR or grille label does not identify the affected site.
- **Run the queued GPU stage.** Use the same local, offline official Owl object and precision as [stress.py](tools/stress.py) on Arc. No autocast substitution. Start with the paired pilot, make a deterministic continue/stop decision, then fill the exact missing cache keys. No tuning under the lock. No sending photos, training, other models, or edits to a sibling. Set offline flags, disable bytecode writes and route any writable temporary and compilation caches into `scratch/`. Runtime entry imports stay limited to built-ins, NumPy, OpenCV and time.
- **Replay on CPU.** Load each script in a private namespace. Feed raw pixels and copied app detections through filter, control and a drawing check. Separate the reusable numeric measurements from the stateful verdict. Verify the winning combination in its actual callback code without measurement shortcuts. Save the options, command, input hashes, counts, per-stage times and counterexamples inside Astra. Append aggregate rows to `results.jsonl` and write `REPORT.md` with the five Thai summary lines. Aim for the first honest report within two hours of go, including partial coverage if the queue intervenes.

## Eight switches and controls

| Switch | Independent change | How a win or loss becomes visible |
|---|---|---|
| W | One joint board and part pass, testing full frame and an offset crop in the pilot | Isolate box utility with the same P1 stream replayed with only its board boxes |
| F | Positive vacancy tests for USB, IR and IC | Count false greens corrected, new false alarms and damage on genuine metal |
| H | Use the photograph as a coarse seed, four corner holes for HC/USB or one hole plus verified edges and pins for IR | Track recovery, displacement, phone distractors and wrong flips |
| S | Remove all verdict memory, including the hold | Compare isolated and rapid snapshots, stale LEDs and live flicker |
| L | Enable the independent side-light and timing suite | Same geometry at two powers and multiple bulb phases. This is an evaluation factor, never a deployed feature |
| G | Check a texture-only grille pass against native row contrast, intact shape and the white-pad term | Separate single openings, double openings, intact pairs and horizontal colour changes |
| C | Adjudicate a disputed part using registered views and W | Compare against v5b's any-NG rule. Test every newly green frame |
| R | Reuse pose for the other view, with full fallback | Compare verdicts and actual median/p95 against full dual measurement |

**Frozen rules for the first run.** Retain `BOARD_MIN=0.10`, `MATCH_MIN=0.40`, `CAST_MIN=1.25`, per-part `T`, and the v5 search cutoffs. Never tune these against the phone photos, rig shots or archive. Measure features in original pixels, normalize distance by the projected part size, and mark out-of-frame cores invalid using a constant-zero valid-pixel mask. No synthetic border replication may certify green.

- **F** tests for visible material left by removal. USB requires both paired interior via minima and separately bounded exposed pad islands. IR requires exposed terminal pairs and a connected background path to the outer site edge. IC requires opposing pad rows plus an uninterrupted board strip between them. Use local intensity ranks against flanking material on the same native rows where possible. Mark clipped, unresolved or unsupported comparisons unknown. Veto OK only on joint physical evidence. Run even if the global correction does nothing.
- **G** retires the radial trough. The normal-photo majority test did not fire on any of the 16 discs. Trace the unmodified look score, which branch won and the white-pad penalty. Test a potential false pass only when the current score is ≥ `T["grille"]` but the template-only score after the same penalty falls below it. Map the existing inner 0.50 R mask to native rows. Compare the median row IQR with the opposite disc's, and separately log the pooled IQR. The latter can jump on 003 blue. Simple horizontal high-pass energy also reverses the ordering on 006. Use neither as an absolute cutoff.
- **First G ablation** is deliberately conservative. A weaker row contrast can challenge the texture rescue only if the opposite disc passes on template evidence alone, the disputed disc also fails its unpenalized mean template similarity at the existing grille threshold, and the existing white-pad penalty is active. Recompute that site without texture rescue only in this joint case. Retain the original decision if unresolved by G and apply the usual visibility rules. Equal readings, two vacant discs or two weak templates give no valid peer for G. Log every triggered site, good mesh lost, both-empty escapes unchanged and points gained or lost. Retire on new escapes or a gain confined to one print.
- **H** uses the original geometry when it is reliable. Use the printed photograph to constrain a weak localization, never as the final PCB pose. Invoke H on rejected poses, a contour swallowed by the mat or the existing weak-search case below 0.74. On HC or USB, group perimeter lines and fit four corner rings. Independently check the pin end and internal layout outside the fitted points. On IR estimate scale and axis from opposing PCB edges. Test both orientations, use the mounting hole for translation only and verify the pin end plus a separate internal chip. Never use a disputed LED or pot for registration. Check the real support for both protruding LED zones. If unresolved, decline the fallback. No relaxation of the match floor.
- **Reference isolation.** Derive normalized offsets only from the existing aggregate good-board references or the median across aligned healthy training interiors prepared separately. Record provenance. No rig marks, photo indices or labels may enter any callback. Log automatic anchor coverage, displacement divided by the site width, wrong flips and poses falsely recovered on empty desks. Review IR separately because its internal offset is much larger than the mat corner error.
- **R** shares the verified transform only on a consistent family, flip and source mask. Otherwise run the two searches independently. Compare with v5b as well as Neon's existing reuse. Time the first full search separately. In the regenerated main rig suite just 15/140 frames trigger v5b's second view. Report R and C by opportunity as well as by total. A large conditional benefit can have little overall impact.
- **W and C** retain the original NG when an empty site is verified. A positive anchor outside the disputed zone can help resolve family or pose. For a proposed NG→OK reversal on a disagreement, discard the NG pose only if it fails independent geometric verification. The other pose must cover every site, pass its original checks and have a unique, correctly placed part box and intact shape at the disputed site. Reject if any vacancy evidence survives. Never infer absence merely from no detection. Evaluate this risky branch separately and discard on a single false green.

**Comparison rows.** Always include unchanged v5, v5b and the hash-pinned v6_neon. Run F, H, G and S singly on v5, R on v5b, the selected P1 board-only stream on v5b, W on that control, then W+C on matched raw/fixed views. Compare W full against W crop only on the common pilot. P1-crop board-only vs P0 changes both framing and prompts. Attribute only the within-stream change to use of returned part boxes. L is a column and temporal stress condition for every applicable row. Include a fixed combined run and remove one supported option at a time to expose regressions. If W is stopped, drop C too and run the P0-only stack. Do not cherry-pick a different option per mode. Use full-callback timing for any shortlisted row. An ablation built from cached features cannot claim the speed gate.

## What the one model call can tell us

**P0** is the exact existing file. **P1** keeps P0 and appends five labels. The complete ordered P1 text, ignoring comments, is below.

```text
[board]
a blue circuit board
a printed circuit board
an electronic module
[grille]
a speaker grille
[ic]
an integrated circuit chip
[usb]
a micro USB port
[pot]
a blue trimmer potentiometer
[ir_led]
an infrared LED
```

Use the organizer's `parse_prompts`, `my_preprocess` and `find` exactly once per deployed frame. The [prompt template](../round2_official/siitec_app.py) uses a speaker grille. Avoid a whole-module query as evidence of mesh. No negatives in the pilot. [Owl.find](../round2_official/siitec_io.py) lines 489–529 takes a maximum within each heading, applies negatives globally, keeps scores strictly above 0.05 before rounding, suppresses overlapping boxes per heading at IoU 0.3, keeps at most 20 per heading and sorts by score. The app then takes the first 50 total. Scores are rounded to three decimals, so retain returned 0.050. `THRESHOLD`, `DEFAULT_THRESHOLD` and `MAX_BOXES` are sample-script settings, not an extra app cut. Never use hidden logits or a second model pass.

Use original coordinates from `part_polys` to identify each physical site. Match `ic` to U3/U2/U1 on the back, `grille` to left/right on the front, `usb` only on FC-75 and `pot` or `ir_led` only on IR. The LED zones lie beyond the board edge. Test centre containment, reject boxes spanning two site centres and assign one box per site by maximum total polygon IoU with score as a tie-breaker. Collapse duplicate support. Compare against displaced, equally sized controls clear of all targets and against genuine vacancies. The evaluator knows the control positions through the synthetic transform. The candidate sees only the current image and detections.

**Framing control in W.** P0 and P1-full use the unchanged full-frame `light_fix`. P1-crop starts with that same corrected image, keeping its global calibration fixed. Estimate the dark photographic quadrilateral on the original frame using the 5×5 blur, Otsu and 2%-perimeter hull approximation recorded in [the inspection](IDEAS.md). Crop only with a single complete convex photograph, a surrounding light margin and a plausible printed interior fully enclosing the board and any protruding sites. Reject ambiguous contours, frame-contacting candidates and a competing card. Without this evidence choose P1-full **before** calling OWL. No retry after detection.

For a verified crop, take the tight axis-aligned bounding rectangle and fill exterior triangles outside the photo polygon with neutral grey from the inner mat. Exclude the paper border from the crop. Return `(unscaled_crop, x0, y0)` as in [the official app](../round2_official/siitec_app.py) lines 979–1009. The app adds offsets once. Do not warp, rotate, manually rescale or translate boxes a second time. The filter still receives the original frame. Unit-check the mapping against synthetic corner boxes and `run_one`. Verify snapshot drawing with the crop shown in its original position. Report crop use, fallback, external-site support, clipped boxes and board loss. The measured scale opportunity of 1.66–1.98× is an input-size estimate only.

**100-view pilot within the matrix.** Use 20 clean views, the 40 green and blue strong views, the first glare+shadow view of each original (20), and the 20 numbered normal rig captures. Index the frozen suites to preserve the RNG stream. Treat each card ID as one original across all sources. Compare P0, P1-full and P1-crop in two matched blocks. Split each condition evenly, process the second block in reverse setting order, allow one excluded warmup per block and setting (six calls). Use identical source bytes. Pair elapsed preprocessing plus synchronized `find` against P0, also logging each component, p95 and cold start. Record board survival, truncation and an occupied/vacant/displaced table for each label. Separate actual crops and fallbacks. Count a shared full-frame result once when keys are identical. Do not charge a cache lookup as model time. For a fallback that reuses a measured P1-full call, use the same measured find duration and the actual fallback preprocessing time in the paired estimate. Label that time as reconstructed.

Advance at most **one** P1 stream. A qualifying label needs unique occupied hits on at least two distinct originals and a larger hit fraction on occupied sites than on both vacant sites and displaced controls. Require both negative groups to be represented. No newly lost usable board, wrong normal decision or NG→OK on clean or normal rig compared with the matched P0 control. Check the pilot for new escapes on stress inputs too. Paired median added preprocessing plus model time must be ≤50 ms (5% of one second). Freeze complete prompts even if some labels stay diagnostic. If both streams qualify, choose the one with more distinct card IDs supporting qualifying labels, preferring full on a tie. If neither does, stop W and C. Mark the discarded settings as **100-view pilot only** with reasons. Fill every column for retained rows. The pilot is a screen on repeated observations, never independent confirmation.

## Inputs and exact cache

| Primary column | N per practice original | Views | Purpose |
|---|---:|---:|---|
| `clean` | 1 | 20 | Exact normal gate |
| `contest` | 8 | 160 | Printed card, rotation and size gate |
| `contest+light_mild` | 7 | 140 | One view per existing palette step |
| `contest+light_strong` | 7 | 140 | Include green grille and blue failures |
| `astra_spot` | 8 | 160 | Four channel settings × two matched strengths |
| `contest+white+glare+shadow` | 8 | 160 | USB and IR false greens |
| **Practice total** | **39** | **780** | 20 originals, repeated measures |

For every standard column start a fresh `fx.make(mode)` and `np.random.default_rng(7)`, as in [the harness](tools/stress.py). Follow sorted practice order with N consecutive views per image. Keep RGB bytes unchanged through replay. N=8 is a fresh sequence compared with N=4 after the first image. Never scale the previous 80-view glare numbers into this table.

**Real rig and team simulator.** Use [labels.json](../real_photos/rig_20261212_1435_normal/labels.json), [index.csv](../real_photos/sim_bulb_rig_20261212_1435/index.csv) and the reviewed pure [simulator](../real_photos/light_sim.py). Do not import or invoke the sibling command-line runners. They perform their own model calls, one forces CPU, and the light runner writes failure files. The numbered 20 captures are primary. Treat `05_OK_1` as a separate repeat of card 05. Preserve **all 21** in sorted-key order when generating seeds. Before inference, verify the source hash, colour, k, geometry, previous-gain flag, split predecessor, haze and parsed boolean ball flag against the index. Store an RGB content hash for each RAM input. The decoded archive belongs to visual review only. The pixel audit found two different white-balance trigger decisions despite identical overall trigger counts.

```python
# Evaluation harness only, with no model imports in preparation
for pi, key in enumerate(sorted(labels)):  # repeat at pi=0, shot_001 at pi=1
    base = decode_original_rgb(key)
    for ci, colour in enumerate(light_sim.COLOURS):  # cyan precedes magenta here
        seed = 1000 + 7 * pi + ci
        rgb, info = light_sim.attack(base, colour, np.random.default_rng(seed))
        verify_index_and_hash(rgb, info, key, colour, seed)
```

Report the main 20 originals and 140 RAM renders, the one repeat and its 7 renders, and reconciliation totals /21 and /147. Keep escapes visible in each group. For the main set break out bulb/spot, previous gains, true colour transition vs same-colour split flag, clipping, visible bulb and haze. Tag the 31 PCB-only photometric disagreements in the analysis ledger, never in candidate code. Count which of them actually failed and whether the first loss was framing, pose, match, site or command. A new real lit session, if supplied, stays separate from this fixed simulated matrix.

**Phones.** Use all 25 top-level JPEGs. Reproduce [run_slop_crop.py](../real_photos/run_slop_crop.py) in the harness. Half-size the original, run the shared framing `detect(["a circuit board"], threshold=0.05)` once per photo, double the top box, centre a clipped 4:3 crop three times the longer side and resize to 640×480 by area. This is an offline framing cost, outside the app pass. Store coordinates and hashes only, regenerate the crop in memory. Hold the crop fixed across entrants. If framing fails, retain a miss out of 25 and record the stage, never silently skip. Confirm the expected count and separately report the nine lit photos and the two problem cases. The supplied truth has 24 NG back views and one OK IR view. Scores measure repeated views of two prints. Do not tune on these, read border text, or copy images into candidates.

**Keys and values.** Keep an immutable input manifest and append-only detection shards inside `scratch/`. Key by operation (`detect` vs `find`), raw and processed RGB hashes, dtype and dimensions, scale/offset transform, ordered labels/phrases and negatives, preprocessing version, official code/model hashes, device, precision, threshold, NMS and limits. Record seed, source, index, pose, colour, strength and lag for audit. Store copied, rounded, sorted app-visible boxes, remap once as in [run_app.py](../round2_work/run_app.py), and record elapsed times and counts separately. A zero-box result is valid, an exception is a failed call. Flush per block and resume by validated key. Do not keep tensors or rely on a filename as an inference feature.

v5 and v5b share P0 because their `my_preprocess` and inputs match. Each distinct P1 input and the v6_neon spatial preprocessor require their own matching keys. Filtering the P1 output down to board boxes is a diagnostic control only. It cannot reproduce the P0 global cap. Never use Neon's spatial/FP16 detections as v5 evidence. If the candidate changes during the batch, preserve the hashes of the run, reuse only matching keys and mark any new comparison pending a queued fill before claiming v7. No GPU use during CPU replay.

## Independent lamp model

Keep the team simulator as a reproducibility column. Its [light field](../real_photos/light_sim.py) references a point 0.25 frame-width from the frame centre along the source direction, adds several wavelengths for some colours, and samples the previous colour. On this rig the photograph is off centre. In Astra anchor the incident dose at the actual closest projected card edge, keep the same geometry across powers and propagate gains in the order recorded in the clip. Look for common failing sites even when the two treatments differ. Leave both external generators untouched.

1. Use the same printer, card and camera ranges as [aug.py](../round2_work/aug.py) for comparability. Keep a reproducible transform into the card plane. Write the illumination calculation independently from the physical brief. Use one geometry, print, random noise realization and compression setting per original across its eight paired views. Balance source directions over the 20 originals so a fixed end is not always closest. Use a white base. Render desk and card in the same field.
2. Let the long card dimension be one unit. Place the source projection beyond an edge, at a slant range of 0.5–2 units from its nearest point. Use equal lateral offset and height h as the declared 45° scenario. For planar position x use `d² = h² + ||x−s||²`, `E(x) = h / (d²)^(3/2)`, `F(x) = E(x)/E(near)`. Add lamp light to room illumination as `I_c(x) × (1 + a × F(x) × colour_c)` in approximate linear light. Use the [sRGB transfer function](https://www.w3.org/TR/css-color-4/#predefined-sRGB) as the camera approximation. Saturate only at the sensor/encoding steps. Round-trip the zero-dose control. Gamma-coded desk ratios cannot be read as absolute irradiance.
3. **Calibrate the observation, not the detector.** Use 43295 as unlit reference and desk strips on the lamp side and far side at equal offsets from the paper, excluding the phone, hand, glare, paper and other cards. Recheck [Claude's nine targets](../neon/FROM_CLAUDE.md) in the observation domain using `(near/far)_lit / (near/far)_unlit − 1` per channel. Report discrepancies rather than forcing a fit. R values 0.29/0.27, G 0.37/0.29 and B 0.69/0.57/0.67/0.65/0.50 imply median targets 0.28, 0.33 and 0.65. One green view also had B ≈0.04. Use single primary channels and report that residual. Check each photo against the other same-colour photos, then fix the pooled median for rendering. Solve the monotone forward desk response for a with fixed geometry on unclipped virtual strips. Flag unidentifiable or saturated fits. Never optimize a on a verdict.
4. First four views use R, G, B and white. White is a scenario with equal-channel addition at the middle target 0.33, since the nine photos do not calibrate white. Repeat the four at the brief's **stress** edge ratio of 2 in the linear model. Log both the linear amplitude and rendered desk response. Report these halves separately. If a calibrated amplitude is already ≥2, mark that pair as a failed strength ordering, never call it a harder case.
5. Let the two non-dominant gain targets fall by a shared 0–30% per scene, with neutral targets on white. Update gains through all intervening bulb steps with `g ← target + (g−target) × exp(−Δt/τ)`. Use τ = one nominal colour dwell of 0.3 s as a lag scenario. Initialize from the previous cycle and evaluate at mid-step. Include the normal exposure gradient, blur, noise, clipping and JPEG chain once. A global multiplicative gain cancels in the unclipped within-frame near/far ratio. Check far-side channels against ambient separately. The phone data cannot identify a webcam time constant. Cross-check any common failure with Gemini by family, affected site and first failing stage.

## Judge-mode replay and diagnosis

**68 additional view slots per prompt set.** Build two ten-sheet rounds from practice, one in room light and one under the recorded RGB cycle. For example, use 02→01, 07→05, 04→09, 03→08, 14→20, then the reverse order for the second round. These are scheduling keys only. Use a shared centre and pose for each same-family swap, with no empty frame within a pair. At the four boundaries between pairs, insert one transition each in order — empty desk, hand/phone beside the card, a partly entering card, and a finger crossing a required site. Include a visible-board truth and a visibility mask for the transitions. Count unsafe green on any identifiable NG, including partially hidden sheets. Score an empty desk separately. Three observations per sheet plus four transition frames make 34 per round.

- **Room light** gets three small physical movements per sheet, all inside the current centre gate. **Cycling** gets three pre-rendered phase images per stationary sheet, one per measured R/G/B plateau with lag. Select cached plateaus by capture timestamp. Their repeats test persistence only, never claim more independent images. Use 300/335/334 ms dwells from the clip, repeating about 969 ms. Start once in each colour. Replay at 0.969, 1.000 and 1.500 s service intervals and the measured service trace. The first is the repeated-colour case, the last fixed interval covers the slower laptop timing in [READY](../READY.md). Quantization to a single image per plateau is a limitation. Replay a white-inclusive sequence from the matched four-colour lamp cache as a separate sensitivity check.
- **Snapshots** get a fresh namespace per isolated view. Also run the same swaps without clearing globals, using rapid completed shots 1 s apart and gaps just beyond the old 2 s window. Reproduce Run, a mode change without Run, and repeat presses after a result. Respect the app's busy guard. No script receives a mode label or truth.
- **Continuous** gets one namespace per round and a script-local virtual clock. Skip intermediate captures when busy. Log capture, arrival at filter, command time, RGB/red latched value, and whether a previous frame completed after the swap. Model sending both commands and live deduplication, plus snapshot resend. No hardware writes. Compare the first, second and third completed decisions on new-sheet captures, seconds to first correct pair, stale green duration, extra reversals after a correct result, and blank false detections. Report in-flight stale exposure separately even when every new-frame verdict is correct.
- **Failure log** follows framing → surviving board boxes → raw/fixed contour and pose → match/type/flip → each site and assigned detection → current decision → latched commands. Trace the actual branch of `pick_view`. The harness's `--diag` recomputes a single fixed view and cannot attribute all v5b failures. For 43300 compare 43301. For S__4628485 check the phone polygon separately from the PCB. Do not assign a cause based solely on `owl_no_board`.

**Decision rule for either callback path.** Green needs all visible sites accepted in this frame. Credible missing evidence yields red and the strongest verified family colour. A valid defect in one visible site can suffice. No board or no usable evidence means off. No inherited verdict. The platform provides no mode flag. Snapshot evaluates once. Live repeats on every newest capture. Score the last valid `LED R` and `RGB` commands independently, using the actual latched values across frames. Start isolated shots from a declared off state, mark missing or malformed commands separately, and preserve the earlier value on live deduplication. Report exact command pairs and the team's verdict proxy side by side. Unit-check OK→off (literal 2), NG→off (0), correct RGB with the wrong red bit (2), and wrong NG colour with red on (2). Of the four example pairs only the first changes under a zero-for-blank convention. The two team rig scripts treat `none` as if red were on. Never infer red from the verbal verdict. Wrong NG colour earns 2, NG→OK earns 0. The matrix and utility derivation are in [IDEAS.md](IDEAS.md). Report both the literal and zero-for-blank interpretations.

## Budget and reporting

| Arc batch at 1 s per call | Count | Approximate inference time |
|---|---:|---:|
| Shared phone framing | 25 | 0m25s |
| P0, all inputs | 780 practice + 25 phone + 68 transitions + 21 rig + 147 simulated = 1,041 | 17m21s |
| Timing warmups for P0 and both P1 settings | 6 | 0m06s |
| Both P1 pilots | 2 × 100 | 3m20s |
| Additional calls only for an advancing P1 | 1,041 − 100 = 941 | 15m41s |
| **Total, stopped / advanced before Neon** | **1,272 / 2,213** | **21m12s / 36m53s** |
| Frozen v6_neon with spatial input | ≤1,041 plus one warmup | ≤17m22s |
| **Total including separate Neon inputs** | **2,314 / 3,255** | **38m34s / 54m15s** |

These are planning bounds at the stated rate, before exact-key savings. P0's pilot is already within its full 1,041. P0 is shared by v5 and v5b. All 147 RAM renders are counted once per stream. No additional OWL calls on saved JPEG versions. Release the one shared lock after filling the required keys. At 1.5 s per call allow about 58–81 min of model time including Neon. Add startup, I/O and queue separately. No second inference on a submitted frame.

Allow **20–30 min CPU** for generation, replay, timing and reporting after implementation. The brief's rough 0.13 s per dual-view filter × 1,041 ≈ 135 s per replay, or 13.5 min for six. Reuse numeric features during exploratory ablations and then time actual callbacks on finalists. Record rates early. Expect **41–67 min** without the extra comparator or **59–84 min with v6_neon** after implementation at the one-second rate, excluding startup and queue. The first report is still due within about two hours of go. If delayed, show partial paired counts with coverage, elapsed stage and outstanding comparisons. Keep final train verification separate.

**One primary table in REPORT.md** — each mode cell must contain `exact/total · NG→OK count`. Include no-board and wrong-colour breakdowns, phone-lit subset, raw LED/RGB points and real-time metrics below the table. A pilot-only option gets its restricted denominator and dashes for unrun cells.

| Option | clean /20 | contest /160 | mild /140 | strong /140 | astra_spot /160 | white+glare+shadow /160 | phone /25 | rig /20 | rig simulated /140 | filter median / p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| Each baseline, eligible option and combination | — | — | — | — | — | — | — | — | — | — |

Tabulate the extra exposure and seven derivatives directly below this table, with all-capture subtotals. Compare the repeat against shot 001 only in normal light as a matched same-card repeat. In simulated light they have different random draws. Do not give card 05 another vote in the original-level analysis.

Use separate numbers for accuracy, bad-board escape, missed board, OK→NG, and wrong NG colour. Per sheet, `points = 2 × correct_red + 2 × correct_rgb`. Give points per ten sheets out of 40 and both live rounds separately. Report median and p95 filter time by mode, including strong light, using actual elapsed time outside the fake clock. Also record model and end-to-end time. Display the worst mode alongside the pooled median.

## What can advance after Phase B

1. Require 20/20 clean, 160/160 contest, zero NG→OK in **every** evaluated mode for the proposed build, at least 23/25 phone with zero escapes, and median `my_filter` below 100 ms. Flag any individual mode over budget. Apply the zero-escape gate to all rig views, including the repeat and all simulated variants, and to early swap frames. Report normal rig regressions separately. Count all failures. Never select solely by reducing green outputs.
2. Against **each** of v5 and v5b, report fixes minus breaks on the same views, points gained and lost, and unique originals improved/tied/worsened on light and glare. Predeclare light (mild, strong and paired spot, equal weight per mode) and glare as separate endpoints. Check stability when removing the single best original. A win that disappears on removal is inconclusive. Tabulate an exact paired sign test on non-tied original-level deltas as a descriptive check, without treating views as independent or claiming an untouched validation set. Require credible gain beyond noise on light or glare against both. Compare the frozen Gemini build on the same inputs. Keep the team bulb and normal rig results as separate checks. Neither increases the number of independent card IDs.
3. **Phase C only.** Package a single self-contained `candidates/v7_<name>/prompts.txt` and `script.py` with a three-line README after the evidence supports it. Validate with the unmodified `tools/stress.py` under the same queue. A fresh six-mode equivalent would need another 780 calls or 13 min, of which the five standard columns are 620 calls or 10m20s. The independent lamp column runs in the driver. Record any discrepancy.
4. Run `train clean` once for the finalist under the queue at the end. The brief's 3,036 views at 1 s cost another **50m36s** before overhead. Compare with an auditable, identical-condition entry reference. If P0 and preprocessing are identical, replay entry on the same exact detection cache. If P1 wins and no compatible entry reference exists, mark the gate pending until a true P0 reference is available. A separate reference would cost up to another 50m36s. Never substitute P1 boxes for P0. No VisA test access.
5. Only after every gate passes produce `CANDIDATE_READY.md` with the Thai summary, comparison, risks and reproduction commands. If evidence falls short, keep the existing entries and state which hypothesis failed. No changes to the hand-in or to any sibling folder.

**Stop at Phase A.** The only current deliverables are [IDEAS.md](IDEAS.md) and this plan.
