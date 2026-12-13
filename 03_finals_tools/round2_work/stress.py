"""Practice pictures through contest_view (printed card under a webcam) N times each -> accuracy + confusion."""
import sys, collections
from common import *
from aug import contest_view
from run_app import load_entry, run_one, verdict

entry, N, strength = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
prompts, ns = load_entry(entry)
rng = np.random.default_rng(1)
conf, ok, tot, bad = collections.Counter(), 0, 0, []
os.makedirs("stress_bad", exist_ok=True)
for k, img in practice():
    for i in range(N):
        ns["history"] = []
        v_img = contest_view(img, rng, strength)
        found, cmds = run_one(prompts, ns, v_img)
        v = verdict(cmds)
        conf[(TRUTH[k], v)] += 1
        ok += v == TRUTH[k]
        tot += 1
        if v != TRUTH[k]:
            bad.append((k, i, v, found[0].get("type") if found else "-", found[0].get("why") if found else ""))
            if len(bad) <= 12:
                cv2.imwrite(f"stress_bad/{k}_{i}_{v}.jpg", cv2.cvtColor(v_img, cv2.COLOR_RGB2BGR))
print(f"stress {entry} N={N} s={strength}: {ok}/{tot} = {ok / tot:.3f}")
for (t, v), n in sorted(conf.items()):
    print(f"  truth {t:6s} -> {v:6s} {n}")
for b in bad[:30]:
    print("  bad", b)
