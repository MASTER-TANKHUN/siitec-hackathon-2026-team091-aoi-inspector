"""Single-load full evaluation matching ev.py --dev, chk_any.py, jitter.py 0.02 6, AST check, and runtime.
NEVER accesses holdout (always excludes lab.HOLD).
Usage: python eval_all.py [script.py] [prompts.txt]
"""
import ast, copy, hashlib, random, sys, time
from pathlib import Path

sys.path.insert(0, r"D:\_siit_hack2026\round1_work\siit_bench\study\p6")
from mass_p10 import cands, owl_only, TR, DEV, so, CLASSES, lab

sc_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"D:\_siit_hack2026\round1_work\submit_v9\script.py")
pt_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(r"D:\_siit_hack2026\round1_work\submit_v9\prompts.txt")

src = sc_path.read_text(encoding="utf-8")
pt = pt_path.read_text(encoding="utf-8-sig")

# AST import check
tree = ast.parse(src)
ALLOWED = {"math", "numpy", "cv2"}
bad_imports = []
for node in ast.walk(tree):
    if isinstance(node, ast.Import):
        for a in node.names:
            if a.name.split(".")[0] not in ALLOWED:
                bad_imports.append(a.name)
    elif isinstance(node, ast.ImportFrom):
        if (node.module or "").split(".")[0] not in ALLOWED:
            bad_imports.append(node.module)

fn = so.load_code(src, "my_filter")

def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    I = w * h
    return I / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - I + 1e-9)

# 1. train0 + timing
C0 = cands(TR, pt)
t0 = time.perf_counter()
F0 = so.apply_filter(fn, TR.folder, TR.records, C0)
dt0 = time.perf_counter() - t0
sc0, per0, _ = so.evaluate(TR.records, F0, CLASSES)
ok_owl = owl_only(C0, F0)
tp0 = sum(v["tp"] for v in per0.values())
fp0 = sum(v["fp"] for v in per0.values())
fn0 = sum(v["fn"] for v in per0.values())

print(f"=== {sc_path.name} (md5={hashlib.md5(sc_path.read_bytes()).hexdigest()[:8]}, pt={hashlib.md5(pt_path.read_bytes()).hexdigest()[:8]}) ===")
print(f"train0 {sc0:.4f} ({tp0}/{fp0}/{fn0}) time={dt0:.2f}s bad_imports={bad_imports}")
for k, v in per0.items():
    print(f"  {k:22s} {v['tp']:2d}/{v['fp']:2d}/{v['fn']:2d} f1 {v['f1']:.3f}")
for r, c, f in zip(TR.records, C0, F0):
    fh, ah = so.match(f, r["boxes"])
    if all(fh) and all(ah):
        continue
    print(" ", r["file"], r["category"])
    for a, h in zip(r["boxes"], ah):
        if h:
            continue
        same = sorted([d for d in c if d["label"] == a["label"]], key=lambda d: -d["score"])
        hits = [(i + 1, round(d["score"], 4), round(iou(d["box"], a["box"]), 2)) for i, d in enumerate(same) if iou(d["box"], a["box"]) >= 0.3]
        print(f"     FN {a['label']} {[int(x) for x in a['box']]} best hits: {hits[:3] or 'NO_CAND'}")
    for d, h in zip(f, fh):
        if not h:
            print(f"     FP {d['label']} {d['score']:.4f} {[int(x) for x in d['box']]}")

# 2. train5
t5_orients = {"r0": sc0}
t5_cls = {k: [per0[k]["f1"]] for k in CLASSES}
for o in lab.ORIENTS:
    if o == "r0":
        continue
    b = lab.bench(f"trainrot_{o}")
    c = cands(b, pt)
    f = so.apply_filter(fn, b.folder, b.records, c)
    s, p, _ = so.evaluate(b.records, f, CLASSES)
    ok_owl &= owl_only(c, f)
    t5_orients[o] = s
    for k in CLASSES:
        t5_cls[k].append(p[k]["f1"])
t5 = sum(t5_orients.values()) / len(t5_orients)
print(f"train5 {t5:.4f} orients={ {k: round(v, 4) for k, v in t5_orients.items()} }")

# 3. dev5 (strictly excluding lab.HOLD — never even runs filter on holdout images)
d5_orients = {}
d5_cls = {k: [] for k in CLASSES}
for o, b in DEV.items():
    c = cands(b, pt)
    idx = [i for i in range(len(b.records)) if i not in lab.HOLD]
    recs_d = [b.records[i] for i in idx]
    c_d = [c[i] for i in idx]
    f_d = so.apply_filter(fn, b.folder, recs_d, c_d)
    ok_owl &= owl_only(c_d, f_d)
    s, p, _ = so.evaluate(recs_d, f_d, CLASSES)
    d5_orients[o] = s
    for k in CLASSES:
        d5_cls[k].append(p[k]["f1"])
d5 = sum(d5_orients.values()) / len(d5_orients)
print(f"dev5   {d5:.4f} orients={ {k: round(v, 4) for k, v in d5_orients.items()} } owl_all={ok_owl}")
for k in CLASSES:
    print(f"  {k:22s} tr5={sum(t5_cls[k])/5:.3f} dev5={sum(d5_cls[k])/5:.3f}")

# 4. jitter (sd=0.02, 6 seeds, identical to jitter.py)
ok0 = [all(a) and all(b) for a, b in (so.match(f, r["boxes"]) for f, r in zip(F0, TR.records))]
jt_tot = []
for seed in range(6):
    rnd = random.Random(seed)
    C = copy.deepcopy(C0)
    for c in C:
        for d in c:
            d["score"] = d["score"] * (1 + rnd.gauss(0, 0.02))
    F = so.apply_filter(fn, TR.folder, TR.records, C)
    s, _, _ = so.evaluate(TR.records, F, CLASSES)
    ok = [all(a) and all(b) for a, b in (so.match(f, r["boxes"]) for f, r in zip(F, TR.records))]
    flips = [TR.records[i]["file"][6:10] + ("-" if ok0[i] else "+") for i in range(len(ok)) if ok[i] != ok0[i]]
    jt_tot.append(s)
    print(f"  jitter seed {seed}: {s:.4f} flips {flips}")
print(f"jitter mean {sum(jt_tot)/len(jt_tot):.4f} min {min(jt_tot):.4f}")
