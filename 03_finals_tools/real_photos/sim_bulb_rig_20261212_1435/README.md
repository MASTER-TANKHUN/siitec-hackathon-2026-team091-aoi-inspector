# Simulated attack-bulb views of the rig photos

Made by `../light_sim.py` from `../rig_20261212_1435_normal/` (21 real webcam photos, labels in its labels.json): every photo x 7 bulb colours = 147 views.
Same seeds as Claude's test script (seed = 1000 + 7*photo_index + colour_index, photos in sorted labels order), so a view here = the view that was scored.
`index.csv`: card (truth), colour, k (lamp / room light at the near card edge), geom (bulb | spot), awb (camera gains for now | previous colour), split_prev_colour (rolling-shutter split), haze, ball (bulb visible in frame).
Truth per card number: `../../round2_work/common.py` TRUTH.
