"""T1 helper: dump the shape of ISA_GAP.json / ISA_GAP_REV_EXT.json."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "papers" / "Bennett_Compiler"


def walk(o, p="", depth=0, maxdepth=3):
    if depth > maxdepth:
        return
    if isinstance(o, dict):
        for k, v in o.items():
            t = type(v).__name__
            n = len(v) if isinstance(v, (list, dict, str)) else ""
            print("%s/%s  <%s%s>" % (p, k, t, (":" + str(n)) if n != "" else ""))
            walk(v, p + "/" + k, depth + 1, maxdepth)
    elif isinstance(o, list) and o:
        first = o[0]
        if isinstance(first, dict):
            print("%s[0] keys: %s" % (p, sorted(first.keys())))
        else:
            print("%s[0] = %r" % (p, first))


for name in sys.argv[1:] or ["ISA_GAP.json", "ISA_GAP_REV_EXT.json"]:
    path = PAPER / name
    print("=" * 70)
    print(path)
    print("=" * 70)
    d = json.loads(path.read_text(encoding="utf-8"))
    walk(d)
