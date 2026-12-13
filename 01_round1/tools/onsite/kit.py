"""Onsite toolkit library (SIITec final). Works with any dataset in the organizer's format:
<set>/images/*.jpg + <set>/labels.json = {"classes": [...], "images": [{file, width, height, category, boxes:[{label, box}]}]}

Workspace layout (created by `onsite.py init`):
  ws.json                      config (data path, classes, class->part, official module path)
  sets/<o>/images, labels.json the given set in 5 orientations (r0 = original)
  split.json                   tune / lock picture indices (same pictures in every orientation)
  cache/emb_<o>.pt             OWLv2 vision embeddings (GPU, once)
  cache/cand_<o>_<md5>.pkl     candidates for one prompts text (fast to reuse, no GPU)
"""
import hashlib, json, math, os, pickle, random, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALL_ORIENTS = ["r0", "r90", "r180", "r270", "mirror"]
# SIITEC_ORIENTS=r0 works on the original pictures only (laptop without NVIDIA: embed r0 first)
ORIENTS = [x for x in os.environ.get("SIITEC_ORIENTS", ",".join(ALL_ORIENTS)).split(",") if x]


# ------------------------------------------------------------------ official module
def import_official(path=None):
    """Import siitec_owl.py from: argument, env SIITEC_OFFICIAL, ../round1_official, or this folder."""
    for p in [path, os.environ.get("SIITEC_OFFICIAL"), HERE.parent / "round1_official",
              HERE.parent / "02_official" / "round1_official", HERE]:
        if p and (Path(p) / "siitec_owl.py").exists():
            sys.path.insert(0, str(Path(p).resolve()))
            import siitec_owl
            return siitec_owl
    raise FileNotFoundError("siitec_owl.py not found: pass --official or set SIITEC_OFFICIAL")


class WS:
    """A workspace folder. All paths are relative to it, so it can be copied to another machine."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.cfg = json.loads((self.root / "ws.json").read_text(encoding="utf-8"))
        self.so = import_official(self.cfg.get("official"))
        for c, part in self.cfg["class_part"].items():          # teach the official module new classes
            if c not in self.so.CLASS_INFO:
                self.so.CLASS_INFO[c] = (part, c)
        self.split = json.loads((self.root / "split.json").read_text(encoding="utf-8"))
        self._sets, self._cands, self._finder, self._emb = {}, {}, None, {}

    # -------------------------------------------------------------- data
    def set(self, o):
        """(images folder, records, classes) of orientation o."""
        if o not in self._sets:
            top = self.root / "sets" / o
            d = json.loads((top / "labels.json").read_text(encoding="utf-8"))
            self._sets[o] = (top / "images", d["images"], d["classes"])
        return self._sets[o]

    @property
    def classes(self):
        return self.cfg["classes"]

    def group_of(self, i):
        return "lock" if i in self._lock else "tune"

    @property
    def _lock(self):
        if not hasattr(self, "_lockset"):
            self._lockset = set(self.split["lock"])
        return self._lockset

    def indices(self, group):
        n = len(self.set("r0")[1])
        if group == "all":
            return list(range(n))
        return [i for i in range(n) if self.group_of(i) == group]

    # -------------------------------------------------------------- OWLv2
    def finder(self):
        """OWLv2 on SIITEC_DEVICE (cuda / xpu / cpu); default: cuda if present, else xpu if present, else cpu."""
        if self._finder is None:
            import torch
            dev = os.environ.get("SIITEC_DEVICE") or ("cuda" if torch.cuda.is_available() else
                                                     "xpu" if getattr(torch, "xpu", None) and torch.xpu.is_available() else "cpu")
            if dev == "cpu":
                torch.set_num_threads(max(1, os.cpu_count() or 4))
            self._finder = self.so.Finder(device=dev)
            print(f"  OWLv2 on {dev}", flush=True)
        return self._finder

    def embeddings(self, o):
        f = self.root / "cache" / f"emb_{o}.pt"
        if o not in self._emb:
            import torch
            if f.exists():
                self._emb[o] = {k: v.to(self.finder().device) for k, v in torch.load(f).items()}
            else:
                folder, recs, _ = self.set(o)
                t = time.time()
                self._emb[o] = self.finder().embed_pictures(folder, recs)
                f.parent.mkdir(exist_ok=True)
                torch.save({k: v.cpu() for k, v in self._emb[o].items()}, f)
                print(f"  embedded {o}: {len(recs)} pictures {time.time() - t:.0f}s", flush=True)
        return self._emb[o]

    def candidates(self, o, prompts_text):
        """All candidates of orientation o for this prompts text; cached on disk (no GPU next time)."""
        key = (o, prompts_text)
        if key not in self._cands:
            h = hashlib.md5(prompts_text.encode("utf-8")).hexdigest()[:10]
            f = self.root / "cache" / f"cand_{o}_{h}.pkl"
            if f.exists():
                self._cands[key] = pickle.loads(f.read_bytes())
            else:
                prompts = parse_prompts(prompts_text, self.classes)
                self._cands[key] = self.finder().find(self.embeddings(o), self.set(o)[1], prompts)
                f.parent.mkdir(exist_ok=True)
                f.write_bytes(pickle.dumps(self._cands[key]))
                (self.root / "cache" / f"prompts_{h}.txt").write_text(prompts_text, encoding="utf-8")
        return self._cands[key]

    def free_gpu(self):
        self._emb.clear()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass


# ------------------------------------------------------------------ prompts
def parse_prompts(text, classes):
    """Same rules as the official UI: [class] header lines, one prompt per line, '#' comments, '-' = not-this."""
    import re
    out, cur = {c: [] for c in classes}, None
    for n, raw in enumerate(text.split("\n"), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.fullmatch(r"\[\s*([A-Za-z0-9_]+)\s*\]", line)
        if m:
            cur = m.group(1) if m.group(1) in out else None
            if cur is None:
                print(f"  warning: prompts line {n}: unknown class {m.group(1)} (ignored)")
        elif cur:
            out[cur].append(line)
    return out


def default_prompts_text(classes, class_part):
    """One readable prompt per class from its name: 'scratch on a metal nut'."""
    lines = []
    for c in classes:
        part = class_part[c]
        defect = c[len(part) + 1:] if c.startswith(part + "_") else c
        lines += [f"[{c}]", f"{defect.replace('_', ' ')} on a {part.replace('_', ' ')}", ""]
    return "\n".join(lines)


def prompts_with(text, cls, extra, replace=False):
    """prompts text with lines added to (or replacing) the block of one class."""
    out, cur, done = [], None, False
    for line in text.split("\n"):
        s = line.split("#", 1)[0].strip()
        if s.startswith("[") and s.endswith("]"):
            if cur == cls and not done:
                out += extra; done = True
            cur = s[1:-1].strip()
            out.append(line)
            continue
        if cur == cls and replace and s and not s.startswith("-"):
            continue
        out.append(line)
    if cur == cls and not done:
        out += extra; done = True
    if not done:
        out += [f"[{cls}]"] + extra
    return "\n".join(out)


# ------------------------------------------------------------------ init helpers
def box_after(box, w, h, mode):
    x1, y1, x2, y2 = box
    if mode == "r90":
        return [y1, w - x2, y2, w - x1]
    if mode == "r180":
        return [w - x2, h - y2, w - x1, h - y1]
    if mode == "r270":
        return [h - y2, x1, h - y1, x2]
    if mode == "mirror":
        return [w - x2, y1, w - x1, y2]
    return list(box)


def make_orients(src_top, ws_root, orients=ALL_ORIENTS):
    """Copy the given set into ws/sets/<o>/ for every orientation (pictures + moved boxes)."""
    from PIL import Image
    ops = {"r90": Image.Transpose.ROTATE_90, "r180": Image.Transpose.ROTATE_180,
           "r270": Image.Transpose.ROTATE_270, "mirror": Image.Transpose.FLIP_LEFT_RIGHT}
    src_top = Path(src_top)
    d = json.loads((src_top / "labels.json").read_text(encoding="utf-8"))
    for o in orients:
        top = Path(ws_root) / "sets" / o
        (top / "images").mkdir(parents=True, exist_ok=True)
        recs = []
        for r in d["images"]:
            im = Image.open(src_top / "images" / r["file"])
            w, h = im.size
            if o == "r0":                                       # original bytes, no re-encode
                (top / "images" / r["file"]).write_bytes((src_top / "images" / r["file"]).read_bytes())
                recs.append(r)
                continue
            im.convert("RGB").transpose(ops[o]).save(top / "images" / r["file"], quality=95)
            sw = o in ("r90", "r270")
            recs.append(dict(r, width=h if sw else w, height=w if sw else h,
                             boxes=[dict(b, box=box_after(b["box"], w, h, o)) for b in r["boxes"]]))
        (top / "labels.json").write_text(json.dumps(dict(d, images=recs), ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"  set {o}: {len(recs)} pictures", flush=True)
    return d


def class_parts(d):
    """class -> part (category), from the pictures that contain each class."""
    seen = defaultdict(Counter)
    for r in d["images"]:
        for b in r["boxes"]:
            seen[b["label"]][r["category"]] += 1
    cats = sorted({r["category"] for r in d["images"]})
    out = {}
    for c in d["classes"]:
        if seen[c]:
            out[c] = seen[c].most_common(1)[0][0]
        else:                                                   # no example: guess from the name
            out[c] = next((p for p in sorted(cats, key=len, reverse=True) if c.startswith(p)), cats[0])
    return out


def make_split(d, lock_frac=0.33, seed=0):
    """Stratified by (category, first label or 'good'). Returns {"tune": [...], "lock": [...]}."""
    groups = defaultdict(list)
    for i, r in enumerate(d["images"]):
        lbl = sorted({b["label"] for b in r["boxes"]})
        groups[(r["category"], lbl[0] if lbl else "good")].append(i)
    rng, lock = random.Random(seed), []
    for k in sorted(groups):
        g = groups[k][:]
        rng.shuffle(g)
        lock += g[: int(round(len(g) * lock_frac))]
    lock = sorted(lock)
    return {"tune": [i for i in range(len(d["images"])) if i not in set(lock)], "lock": lock,
            "lock_frac": lock_frac, "seed": seed}


# ------------------------------------------------------------------ parallel my_filter
_W = {}


def _winit(official, class_part, script):
    so = import_official(official)
    for c, part in class_part.items():
        if c not in so.CLASS_INFO:
            so.CLASS_INFO[c] = (part, c)
    _W["so"], _W["fn"] = so, so.load_code(script, "my_filter")


def _wrun(job):
    folder, recs, cands = job
    return _W["so"].apply_filter(_W["fn"], folder, recs, cands)


class Runner:
    """Runs my_filter over many pictures with a process pool (script compiled once per worker)."""

    def __init__(self, ws, script, workers=None):
        self.ws, self.script = ws, script
        self.workers = workers or max(1, min(12, (os.cpu_count() or 4) - 2))
        self.pool = None

    def __enter__(self):
        if self.workers > 1:
            self.pool = ProcessPoolExecutor(self.workers, initializer=_winit,
                                            initargs=(self.ws.cfg.get("official"), self.ws.cfg["class_part"], self.script))
        else:
            _winit(self.ws.cfg.get("official"), self.ws.cfg["class_part"], self.script)
        return self

    def __exit__(self, *a):
        if self.pool:
            self.pool.shutdown()

    def run(self, folder, recs, cands):
        if not self.pool:
            return _wrun((folder, recs, cands))
        k = max(1, math.ceil(len(recs) / (self.workers * 3)))
        jobs = [(folder, recs[i:i + k], cands[i:i + k]) for i in range(0, len(recs), k)]
        out = []
        for part in self.pool.map(_wrun, jobs):
            out += part
        return out


# ------------------------------------------------------------------ evaluation
def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def evaluate(ws, script, prompts_text, groups=("tune",), orients=ORIENTS, errors=False, part=None, workers=None):
    """-> {group: {"per_orient", "mean", "per_class"}}, error rows. 'lock' only when asked for."""
    so, classes = ws.so, ws.classes
    if part:
        classes = [c for c in classes if ws.cfg["class_part"][c] == part]
    res = {g: {"per_orient": {}, "per_class": Counter()} for g in groups}
    errs = []
    want = set()
    for g in groups:
        want |= set(ws.indices(g))
    with Runner(ws, script, workers) as R:
        for o in orients:
            folder, recs, _ = ws.set(o)
            C = ws.candidates(o, prompts_text)
            idx = [i for i in sorted(want) if part is None or recs[i]["category"] == part]
            found = dict(zip(idx, R.run(folder, [recs[i] for i in idx], [C[i] for i in idx])))
            for g in groups:
                gi = [i for i in idx if g == "all" or ws.group_of(i) == g]
                s, pc, marks = so.evaluate([recs[i] for i in gi], [found[i] for i in gi], classes)
                res[g]["per_orient"][o] = round(s, 4)
                for c, v in pc.items():
                    res[g]["per_class"][c] += v["f1"] / len(orients)
                if errors and g != "lock":
                    errs += error_rows(o, g, [recs[i] for i in gi], [C[i] for i in gi], [found[i] for i in gi], marks)
    for g in groups:
        po = res[g]["per_orient"]
        res[g]["mean"] = round(sum(po.values()) / len(po), 4)
        res[g]["per_class"] = {c: round(v, 3) for c, v in res[g]["per_class"].items()}
    return res, errs


def error_rows(o, g, recs, cands, found, marks):
    """FN kinds: NO_CAND (OWLv2 has no box of that label with IoU>=0.5), OTHER_LABEL (a box of another
    label fits and outscores every right-label box), FILTERED (a right box existed, my_filter dropped it).
    FP kinds: WRONG_LABEL (truth of another label there), LOCAL (right label, box off), EXTRA."""
    rows = []
    for r, c, f, (fh, ah) in zip(recs, cands, found, marks):
        for a, hit in zip(r["boxes"], ah):
            if hit:
                continue
            same = sorted([d for d in c if d["label"] == a["label"]], key=lambda d: -d["score"])
            ok = [(k + 1, d["score"], iou(d["box"], a["box"])) for k, d in enumerate(same) if iou(d["box"], a["box"]) >= 0.5]
            other = [d for d in c if d["label"] != a["label"] and iou(d["box"], a["box"]) >= 0.5]
            best_other = max(other, key=lambda d: d["score"], default=None)
            if not ok:
                kind = "OTHER_LABEL" if best_other else "NO_CAND"
            elif best_other and best_other["score"] > ok[0][1]:
                kind = "OTHER_LABEL"
            else:
                kind = "FILTERED"
            rows.append({"o": o, "g": g, "file": r["file"], "type": "FN", "label": a["label"], "kind": kind,
                         "best": [round(v, 3) for v in ok[0]] if ok else None,
                         "other": [best_other["label"], round(best_other["score"], 3)] if best_other else None})
        truth = r["boxes"]
        for d, hit in zip(f, fh):
            if hit:
                continue
            over = [a for a in truth if iou(d["box"], a["box"]) >= 0.3]
            kind = ("LOCAL" if any(a["label"] == d["label"] for a in over) else "WRONG_LABEL") if over else "EXTRA"
            rows.append({"o": o, "g": g, "file": r["file"], "type": "FP", "label": d["label"], "kind": kind,
                         "score": round(d["score"], 4), "truth": sorted({a["label"] for a in truth}) or ["good"]})
    return rows


def oracle_class(ws, prompts_text, cls, group="tune", orients=ORIENTS):
    """Filter-free quality of a class's candidates: recall@any (answer boxes that have a right-label box
    with IoU>=0.5) and the best F1 reachable with one raw-score threshold + one box per hit."""
    part = ws.cfg["class_part"][cls]
    pts = []          # (score, is_tp)
    n_gt = hit = 0
    for o in orients:
        _, recs, _ = ws.set(o)
        C = ws.candidates(o, prompts_text)
        for i in ws.indices(group):
            r = recs[i]
            if r["category"] != part:
                continue
            gts = [a["box"] for a in r["boxes"] if a["label"] == cls]
            n_gt += len(gts)
            ds = sorted([d for d in C[i] if d["label"] == cls], key=lambda d: -d["score"])
            used = set()
            for g_i, g in enumerate(gts):
                if any(iou(d["box"], g) >= 0.5 for d in ds):
                    hit += 1
            for d in ds:
                m = next((k for k, g in enumerate(gts) if k not in used and iou(d["box"], g) >= 0.5), None)
                if m is not None:
                    used.add(m)
                pts.append((d["score"], m is not None))
    pts.sort(key=lambda x: -x[0])
    best, best_th, tp = 0.0, None, 0
    for k, (s, t) in enumerate(pts, 1):
        tp += t
        f1 = 2 * tp / (k + n_gt) if n_gt else 0.0
        if f1 > best:
            best, best_th = f1, s
    return {"recall_any": round(hit / n_gt, 3) if n_gt else None, "best_f1": round(best, 3),
            "best_th": round(best_th, 4) if best_th else None, "n_gt": n_gt}


def jitter(ws, script, prompts_text, group="tune", sd=0.02, seeds=6, orients=("r0",)):
    """Robustness: multiply every candidate score by (1 + N(0, sd)) and rescore."""
    out = []
    for s in range(seeds):
        rng = random.Random(1000 + s)
        key = f"__jit{s}"
        for o in orients:
            C = ws.candidates(o, prompts_text)
            ws._cands[(o, prompts_text + key)] = [[dict(d, score=round(max(0.0, d["score"] * (1 + rng.gauss(0, sd))), 4))
                                                    for d in ds] for ds in C]
        r, _ = evaluate(ws, script, prompts_text + key, groups=(group,), orients=orients)
        out.append(r[group]["mean"])
        for o in orients:
            ws._cands.pop((o, prompts_text + key), None)
    return out


def export_json(ws, team, prompts_text, script, train_score, out_path):
    so = ws.so
    d = so.make_export(team, parse_prompts(prompts_text, ws.classes), script, train_score)
    d["prompts_text"] = prompts_text
    Path(out_path).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    return out_path
