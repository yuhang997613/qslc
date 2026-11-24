"""T1 step 2: dump the full emitted MIR of every program carrying an in_place site.

Writes one .mir per program under this directory's _mir/ and prints it, so the
wave-value bindings (`MMop pass <name> <reg>`) can be read against each wave
operation's src1.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PAPER = ROOT / "papers" / "Bennett_Compiler"
sys.path.insert(0, str(PAPER))

import measure_isa_gap as M  # noqa: E402

MIRDIR = HERE / "_mir"


def main() -> int:
    MIRDIR.mkdir(exist_ok=True)
    doc = json.loads((PAPER / "ISA_GAP.json").read_text(encoding="utf-8"))
    for p in doc["programs"]:
        if not p.get("in_place"):
            continue
        name, src = p["program"], p["source"]
        path = ROOT / src.replace("\\", "/")
        if not path.exists():
            hits = M.resolve(name)
            path = hits[0]
        out = MIRDIR / (name + ".mir")
        rep, emitted, err, cmd = M.run_bennett(path, out, False)
        assert err is None, (name, err)
        print("=" * 78)
        print("%s   (%s)" % (name, path.relative_to(ROOT)))
        print("  partition: eligible=%d injected=%d unenc=%d in_place=%d"
              % (rep["eligible"], rep["injected"], rep["unencodable"], rep["in_place"]))
        print("=" * 78)
        for i, inst in enumerate(emitted):
            print("%3d  %-18s %-14s %-6s %-6s %-6s imm=%s"
                  % (i, inst["op"], inst["func"], inst["dest"], inst["src1"],
                     inst["src2"], inst["imm"]))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
