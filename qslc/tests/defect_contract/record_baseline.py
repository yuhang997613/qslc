#!/usr/bin/env python3
"""record_baseline.py <compiler.exe> - 用指定编译器录制语料基线 (契约前编译器 = 原始基线)."""
import hashlib, json, subprocess, sys, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXE = Path(sys.argv[1])
def stream(p):
    d = p.read_bytes()
    if len(d) < 18 or d[:4] != b"QIS2": return None
    n = int.from_bytes(d[6:10], "little")
    return d[18:18 + 4 * n]
def sha16(b): return hashlib.sha256(b).hexdigest()[:16].upper() if b is not None else "none"
tmp = Path(tempfile.mkdtemp())
rows = []
for f in sorted(p for p in ROOT.rglob("*.qs") if "_probe_" not in p.name and "defect_contract" not in str(p) and "audit" not in str(p)):
    out = tmp / "o.qis2"
    if out.exists(): out.unlink()
    r = subprocess.run([str(EXE), "compile", str(f), "-o", str(out)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    rows.append({"file": str(f.relative_to(ROOT)), "exit": r.returncode,
                 "stream_sha16": sha16(stream(out)) if out.exists() else "none",
                 "file_sha16": sha16(out.read_bytes()) if out.exists() else "none"})
json.dump({"recorded_with": str(EXE), "rows": rows}, open(HERE / "baseline_hashes.json", "w"), indent=1)
print("recorded", len(rows), "rows with", EXE.name,
      "| accepted:", sum(1 for x in rows if x["exit"] == 0))
