import re, subprocess, json, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXE = ROOT / "target" / "release" / "qslc.exe"
tmp = Path(tempfile.mkdtemp())
pat = re.compile(r"warning: (\d+) operation\(s\) have no QIS2 instruction encoding.*?: (.*)$")
rows = []
for p in sorted(x for x in ROOT.rglob("*.qs") if "_probe_" not in x.name and "defect_contract" not in str(x)):
    out = tmp / "o.qis2"
    if out.exists(): out.unlink()
    r = subprocess.run([str(EXE), "compile", str(p), "-o", str(out)], capture_output=True,
                       text=True, encoding="utf-8", errors="replace", timeout=300)
    log = (r.stdout or "") + (r.stderr or "")
    m = pat.search(log)
    if r.returncode == 0 and m:
        ops = [x.strip().split("@")[0] for x in m.group(2).split(",")]
        rows.append({"file": str(p.relative_to(ROOT)), "gaps": int(m.group(1)), "ops": ops})
accepted = subprocess.run([str(EXE), "compile", str(HERE / "probes" / "control_clean.qs"),
                           "-o", str(tmp / "c.qis2")], capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
from collections import Counter
cnt = Counter(o for r_ in rows for o in r_["ops"])
print("programs compiling WITH exit 0:", "measured below")
print("programs that succeed but silently drop semantics:", len(rows))
print("total dropped operations:", sum(r_["gaps"] for r_ in rows))
print("op frequency:", dict(cnt.most_common(12)))
for r_ in rows[:10]:
    print("   ", r_["file"], r_["gaps"], r_["ops"][:6])
json.dump({"affected": rows, "op_frequency": dict(cnt)}, open(HERE / "ENCODING_GAP_EVIDENCE.json", "w"), indent=1, ensure_ascii=False)
