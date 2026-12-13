"""Run named text-patch variants of a base script on train5 + dev5 (no hold). One process, shared candidates.
python -X utf8 exp.py <variants_module> [base_script]   -> appends to exp_log.jsonl
variants_module defines VARIANTS = [(name, [(old, new), ...]), ...]
"""
import importlib, json, sys, time
from pathlib import Path
import ev

HERE = Path(__file__).parent
mod = importlib.import_module(sys.argv[1])
base = (HERE / (sys.argv[2] if len(sys.argv) > 2 else "script.py")).read_text(encoding="utf-8")
pt = (HERE / "prompts.txt").read_text(encoding="utf-8-sig")
for name, patches in mod.VARIANTS:
    src = base
    for old, new in patches:
        n = src.count(old)
        assert n == 1, f"{name}: patch found {n} times: {old[:60]!r}"
        src = src.replace(old, new)
    t = time.time()
    out, _ = ev.evaluate(src, pt)
    row = {"name": name, "train0": out["train"]["per_orient"]["r0"], "train5": out["train"]["mean5"],
           "dev0": out["dev"]["per_orient"]["r0"], "dev5": out["dev"]["mean5"],
           "dev_cls": out["dev"]["per_class"], "train_cls": out["train"]["per_class"]}
    print(f"{name:28s} train0 {row['train0']:.4f} train5 {row['train5']:.4f} dev0 {row['dev0']:.4f} dev5 {row['dev5']:.4f} ({time.time()-t:.0f}s)", flush=True)
    with open(HERE / "exp_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (HERE / "variants_src").mkdir(exist_ok=True)
    (HERE / "variants_src" / f"{name}.py").write_text(src, encoding="utf-8")
