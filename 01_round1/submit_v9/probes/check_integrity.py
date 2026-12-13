import ast, hashlib
from pathlib import Path

def info(p):
    b = Path(p).read_bytes()
    crlf = b.count(b"\r\n")
    lf_only = b.count(b"\n") - crlf
    eol = "CRLF" if crlf > 0 and lf_only == 0 else ("LF" if crlf == 0 else f"MIXED(CRLF={crlf},LF={lf_only})")
    md5_raw = hashlib.md5(b).hexdigest()
    md5_lf = hashlib.md5(b.replace(b"\r\n", b"\n")).hexdigest()
    print(p)
    print(f"  EOL={eol} bytes={len(b)} MD5_raw={md5_raw[:8]} ({md5_raw}) MD5_LF={md5_lf[:8]} ({md5_lf})")

print("=== SUBMIT_V9 HASHES ===")
info(r"D:\_siit_hack2026\round1_work\submit_v9\script.py")
info(r"D:\_siit_hack2026\round1_work\submit_v9\prompts.txt")

print("\n=== PROTECTED FILES CHECK (MUST BE UNTOUCHED) ===")
info(r"D:\_siit_hack2026\round1_work\submit_v8\script.py")
info(r"D:\_siit_hack2026\round1_work\submit_v8\prompts.txt")
info(r"C:\Users\OS\Downloads\siitec_round1_091_อะไรนะ.json")

print("\n=== AST IMPORT & RULE CHECK ON submit_v9/script.py ===")
src = Path(r"D:\_siit_hack2026\round1_work\submit_v9\script.py").read_text(encoding="utf-8")
tree = ast.parse(src)
imps = []
for n in ast.walk(tree):
    if isinstance(n, ast.Import): imps += [a.name for a in n.names]
    elif isinstance(n, ast.ImportFrom): imps.append(n.module)
print("  Imports:", sorted(set(imps)))
bad_tokens = ["train_", "bench_", ".jpg", ".png", "open(", "Path(", "os."]
hits = [t for t in bad_tokens if t in src]
print("  Forbidden token scan:", hits)
