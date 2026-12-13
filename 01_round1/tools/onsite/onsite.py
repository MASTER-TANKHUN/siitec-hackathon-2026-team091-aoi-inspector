"""SIITec onsite toolkit CLI. Run from anywhere:  python -X utf8 onsite.py <command> ...

  init     WS --data DIR_OR_ZIP [--lock 0.33] [--official DIR]   make workspace: 5 orientations, tune/lock split
  embed    WS                                                    OWLv2 vision pass for all orientations (GPU, once)
  score    WS SCRIPT PROMPTS [--lock] [--all] [--part P]          F1 per orientation / per class (lock only with --lock)
  errors   WS SCRIPT PROMPTS [--part P] [--top N]                 why answers were missed / extra boxes appeared
  trace    WS SCRIPT PROMPTS FILE [--o r0]                        one picture: answers, output, candidates
  oracle   WS PROMPTS [--cls C]                                   prompt quality per class without any filter
  prompts  WS PROMPTS CLS "p1" "p2" ... [--replace]               try extra prompts for one class (oracle + rank)
  autoprompt WS PROMPTS [--cls C] [--out FILE]                    search prompts per class from a phrase bank
  baseline WS PROMPTS --out SCRIPT                                generic filter, numbers tuned on tune pictures
  scan     WS SCRIPT PROMPTS [--cls C] [--mult 0.7,0.85,1,1.15,1.3]  THRESHOLD scan of a script (plateau check)
  jitter   WS SCRIPT PROMPTS                                      score noise test (+-2%, 6 seeds, r0)
  export   WS SCRIPT PROMPTS --team NAME --out FILE.json          submission JSON (score = all pictures, r0)
"""
import argparse, json, re, sys, time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kit
import baseline as bl


def rd(p):
    return Path(p).read_text(encoding="utf-8-sig")


def show(res):
    for g, v in res.items():
        po = "  ".join(f"{o} {s:.4f}" for o, s in v["per_orient"].items())
        print(f"[{g}] mean {v['mean']:.4f}   {po}")
    cls = list(next(iter(res.values()))["per_class"])
    print("  " + " " * 26 + "  ".join(f"{g:>6s}" for g in res))
    for c in cls:
        print(f"  {c:26s}" + "  ".join(f"{res[g]['per_class'][c]:6.3f}" for g in res))


def cmd_init(a):
    src = Path(a.data)
    if src.suffix == ".zip":
        import zipfile
        dst = Path(a.ws) / "_src"; dst.mkdir(parents=True, exist_ok=True)
        zipfile.ZipFile(src).extractall(dst)
        src = next(p.parent for p in dst.rglob("labels.json"))
    if not (src / "labels.json").exists():
        src = next(p.parent for p in src.rglob("labels.json"))
    ws = Path(a.ws); ws.mkdir(parents=True, exist_ok=True)
    d = kit.make_orients(src, ws)
    parts = kit.class_parts(d)
    split = kit.make_split(d, a.lock, a.seed)
    (ws / "split.json").write_text(json.dumps(split, indent=1), encoding="utf-8")
    cfg = {"data": str(src.resolve()), "classes": d["classes"], "class_part": parts,
           "official": str(Path(a.official).resolve()) if a.official else None, "made": time.strftime("%Y-%m-%d %H:%M")}
    (ws / "ws.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    (ws / "prompts_default.txt").write_text(kit.default_prompts_text(d["classes"], parts), encoding="utf-8")
    cnt = Counter(b["label"] for r in d["images"] for b in r["boxes"])
    print(f"workspace {ws}: {len(d['images'])} pictures, tune {len(split['tune'])}, lock {len(split['lock'])}")
    for c in d["classes"]:
        print(f"  {c:28s} part {parts[c]:12s} boxes {cnt[c]}")
    print(f"  good pictures: {sum(1 for r in d['images'] if not r['boxes'])}")


def cmd_embed(a):
    ws = kit.WS(a.ws)
    for o in kit.ORIENTS:
        ws.embeddings(o)
        ws.free_gpu()
    print("embeddings ready")


def groups_of(a):
    return ("all",) if a.all else (("tune", "lock") if a.lock else ("tune",))


def cmd_score(a):
    ws = kit.WS(a.ws)
    t = time.time()
    res, _ = kit.evaluate(ws, rd(a.script), rd(a.prompts), groups=groups_of(a), part=a.part)
    show(res)
    print(f"({time.time() - t:.0f}s)")


def cmd_errors(a):
    ws = kit.WS(a.ws)
    res, errs = kit.evaluate(ws, rd(a.script), rd(a.prompts), groups=("tune",), errors=True, part=a.part)
    show(res)
    tab = defaultdict(Counter)
    for e in errs:
        tab[e["label"]][f"{e['type']}:{e['kind']}"] += 1
    kinds = ["FN:NO_CAND", "FN:OTHER_LABEL", "FN:FILTERED", "FP:WRONG_LABEL", "FP:LOCAL", "FP:EXTRA"]
    print("\nerrors on tune (all 5 orientations)\n  " + " " * 26 + "".join(f"{k:>15s}" for k in kinds))
    for c in sorted(tab):
        print(f"  {c:26s}" + "".join(f"{tab[c][k]:15d}" for k in kinds))
    print("  NO_CAND -> prompts | OTHER_LABEL -> prompts or a label rule | FILTERED -> filter too strict |"
          " WRONG_LABEL/EXTRA -> filter too loose | LOCAL -> box choice")
    worst = Counter((e["file"], e["label"], e["type"], e["kind"]) for e in errs)
    print(f"\nmost repeated (file, label, type, kind) over orientations, top {a.top}:")
    for (f, l, t, k), n in worst.most_common(a.top):
        print(f"  {n}x {f} {l} {t} {k}")
    out = Path(a.ws) / "last_errors.json"
    out.write_text(json.dumps(errs, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"details: {out}")


def cmd_trace(a):
    ws = kit.WS(a.ws)
    folder, recs, _ = ws.set(a.o)
    i = next(k for k, r in enumerate(recs) if r["file"] == a.file)
    if ws.group_of(i) == "lock":
        sys.exit("lock picture: trace refused (keep lock unseen)")
    r, C = recs[i], ws.candidates(a.o, rd(a.prompts))[i]
    kit._winit(ws.cfg.get("official"), ws.cfg["class_part"], rd(a.script))
    found = kit._wrun((folder, [r], [C]))[0]
    print("answers:")
    for b in r["boxes"]:
        same = sorted([d for d in C if d["label"] == b["label"]], key=lambda d: -d["score"])
        hits = [(k + 1, round(d["score"], 4), round(kit.iou(d["box"], b["box"]), 2)) for k, d in enumerate(same) if kit.iou(d["box"], b["box"]) >= 0.3][:3]
        other = sorted([(round(d["score"], 4), d["label"], round(kit.iou(d["box"], b["box"]), 2)) for d in C
                        if d["label"] != b["label"] and kit.iou(d["box"], b["box"]) >= 0.5], reverse=True)[:3]
        print(f"  {b['label']:26s} {[int(v) for v in b['box']]}  right-label (rank,score,iou): {hits or 'NO_CAND'}  other labels: {other}")
    print("output:")
    for d in found:
        m = max((kit.iou(d["box"], b["box"]) for b in r["boxes"] if b["label"] == d["label"]), default=0)
        print(f"  {d['label']:26s} {d['score']:.4f} {[int(v) for v in d['box']]}  {'HIT' if m >= 0.5 else 'MISS'} (iou {m:.2f})")
    print("top candidates:")
    for d in sorted(C, key=lambda d: -d["score"])[:8]:
        print(f"  {d['label']:26s} {d['score']:.4f} {[int(v) for v in d['box']]}")


def cmd_oracle(a):
    ws = kit.WS(a.ws)
    pt = rd(a.prompts)
    for c in ([a.cls] if a.cls else ws.classes):
        print(f"  {c:26s}", kit.oracle_class(ws, pt, c))


def cmd_prompts(a):
    ws = kit.WS(a.ws)
    pt = rd(a.prompts)
    print(f"  {'base':40s}", kit.oracle_class(ws, pt, a.cls))
    for p in a.items:
        q = kit.prompts_with(pt, a.cls, [p], replace=a.replace)
        print(f"  {p[:40]:40s}", kit.oracle_class(ws, q, a.cls))


SYN = {"scratch": ["scratch", "scrape", "scuff mark", "scratched surface"], "crack": ["crack", "fissure", "split", "fracture"],
       "hole": ["hole", "puncture", "pit", "small hole"], "cut": ["cut", "slit", "gash", "notch"],
       "bent": ["bent", "deformed", "bent tip", "folded edge"], "color": ["stain", "paint mark", "discoloration", "color spot"],
       "contamination": ["contamination", "foreign object", "debris", "dirt"], "print": ["print", "ink text", "printed letters", "writing"],
       "broken": ["broken", "chipped", "broken edge", "missing piece"], "flip": ["upside down", "flipped", "back side"],
       "rust": ["rust", "corrosion"], "dent": ["dent", "dented surface"], "missing": ["missing", "absent part"],
       "squeeze": ["squeezed", "crushed"], "glue": ["glue", "adhesive residue"], "poke": ["poke", "puncture"],
       "fold": ["fold", "crease"], "thread": ["loose thread", "fraying"], "liquid": ["liquid", "spill"],
       "faulty": ["faulty", "defective"], "large": ["large"], "small": ["small"]}


def phrases(cls, part):
    words = (cls[len(part) + 1:] if cls.startswith(part + "_") else cls).split("_")
    head = [w for w in words if w in SYN] or words
    variants = set()
    p = part.replace("_", " ")
    for w in head:
        for s in SYN.get(w, [w]):
            extra = " ".join(x for x in words if x != w)
            core = f"{extra} {s}".strip()
            for t in ("{d} on a {p}", "a {p} with {d}", "{d}", "a {d}", "{d} on {p} surface", "close-up of {d} on a {p}"):
                variants.add(t.format(d=core, p=p))
    return sorted(variants)


def cmd_autoprompt(a):
    ws = kit.WS(a.ws)
    pt = rd(a.prompts)
    classes = [a.cls] if a.cls else ws.classes
    for c in classes:
        part = ws.cfg["class_part"][c]
        base = kit.oracle_class(ws, pt, c)
        cand = phrases(c, part)
        print(f"\n{c}: base {base}  trying {len(cand)} phrases")
        scored = []
        for p in cand:
            q = kit.prompts_with(pt, c, [p], replace=True)
            r = kit.oracle_class(ws, q, c)
            scored.append((r["best_f1"], r["recall_any"] or 0, p))
            for o in kit.ORIENTS:                       # do not keep every trial in memory
                ws._cands.pop((o, q), None)
        scored.sort(reverse=True)
        for f, rc, p in scored[:8]:
            print(f"   {f:.3f} rec {rc:.3f}  {p}")
        chosen, best = [scored[0][2]], scored[0][0]
        for f, rc, p in scored[1:6]:                    # greedy: add a phrase only if the oracle F1 rises
            q = kit.prompts_with(pt, c, chosen + [p], replace=True)
            r = kit.oracle_class(ws, q, c)
            if r["best_f1"] > best + 0.005:
                chosen.append(p); best = r["best_f1"]
        print(f"  -> {c}: {chosen}  oracle F1 {best:.3f} (base {base['best_f1']:.3f})")
        if best > base["best_f1"] + 0.005:
            pt = kit.prompts_with(pt, c, chosen, replace=True)
    if a.out:
        Path(a.out).write_text(pt, encoding="utf-8")
        print(f"\nwrote {a.out}")


def cmd_baseline(a):
    ws = kit.WS(a.ws)
    pt = rd(a.prompts)
    t = time.time()
    p, s = bl.tune(ws, pt)
    src = bl.write_script(p)
    Path(a.out).write_text(src, encoding="utf-8")
    print(f"simulated tune {s:.4f} ({time.time() - t:.0f}s); checking with the real filter...")
    res, _ = kit.evaluate(ws, src, pt, groups=("tune",))
    show(res)
    print(f"wrote {a.out}")


def cmd_scan(a):
    ws = kit.WS(a.ws)
    base, pt = rd(a.script), rd(a.prompts)
    th = dict(re.findall(r'^\s+"([A-Za-z0-9_]+)":\s+([0-9.]+),', base.split("THRESHOLD", 1)[1].split("}", 1)[0], re.M))
    mults = [float(x) for x in a.mult.split(",")]
    for c in ([a.cls] if a.cls else list(th)):
        line = re.search(rf'^(\s+)"{c}":\s+[0-9.]+,', base.split("THRESHOLD", 1)[1], re.M).group(0)
        part = ws.cfg["class_part"][c]
        row = []
        for m in mults:
            v = round(float(th[c]) * m, 4)
            src = base.replace(line, re.sub(r"[0-9.]+,$", f"{v},", line), 1)
            res, _ = kit.evaluate(ws, src, pt, groups=("tune",), part=part)
            row.append(f"x{m:g}={v}: {res['tune']['mean']:.4f} ({res['tune']['per_class'][c]:.3f})")
        print(f"  {c:26s} " + " | ".join(row), flush=True)


def cmd_jitter(a):
    ws = kit.WS(a.ws)
    v = kit.jitter(ws, rd(a.script), rd(a.prompts))
    print(f"jitter r0 tune: mean {sum(v) / len(v):.4f} min {min(v):.4f} max {max(v):.4f}  {v}")


def cmd_export(a):
    ws = kit.WS(a.ws)
    res, _ = kit.evaluate(ws, rd(a.script), rd(a.prompts), groups=("all",), orients=("r0",))
    s = res["all"]["mean"]
    kit.export_json(ws, a.team, rd(a.prompts), rd(a.script), round(s, 4), a.out)
    print(f"all pictures r0 score {s:.4f} -> {a.out}  (check the same number in the official notebook)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    def add(name, *pos, **flags):
        p = sp.add_parser(name)
        for x in pos:
            p.add_argument(x)
        for k, v in flags.items():
            p.add_argument(f"--{k}", **v)
        return p
    add("init", "ws", data=dict(required=True), lock=dict(type=float, default=0.33), seed=dict(type=int, default=0), official=dict(default=None))
    add("embed", "ws")
    for n in ("score",):
        add(n, "ws", "script", "prompts", lock=dict(action="store_true"), all=dict(action="store_true"), part=dict(default=None))
    add("errors", "ws", "script", "prompts", part=dict(default=None), top=dict(type=int, default=15))
    add("trace", "ws", "script", "prompts", "file", o=dict(default="r0"))
    add("oracle", "ws", "prompts", cls=dict(default=None))
    p = add("prompts", "ws", "prompts", "cls", replace=dict(action="store_true")); p.add_argument("items", nargs="+")
    add("autoprompt", "ws", "prompts", cls=dict(default=None), out=dict(default=None))
    add("baseline", "ws", "prompts", out=dict(required=True))
    add("scan", "ws", "script", "prompts", cls=dict(default=None), mult=dict(default="0.7,0.85,1,1.15,1.3"))
    add("jitter", "ws", "script", "prompts")
    add("export", "ws", "script", "prompts", team=dict(required=True), out=dict(required=True))
    a = ap.parse_args()
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
