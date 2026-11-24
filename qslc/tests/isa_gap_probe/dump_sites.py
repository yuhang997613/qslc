"""T1 helper: dump the in_place site records from ISA_GAP.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "papers" / "Bennett_Compiler"

d = json.loads((PAPER / "ISA_GAP.json").read_text(encoding="utf-8"))
print("summary:", json.dumps(d["summary"], ensure_ascii=False)[:600])
print()
for p in d["programs"]:
    sites = p.get("sites") or []
    if not sites:
        continue
    print("PROGRAM", p["program"], "in_place=", p.get("in_place"))
    print("  site[0] =", json.dumps(sites[0], ensure_ascii=False)[:1500])
    break
