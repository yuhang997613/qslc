"""T1 probe, step 1: locate the 14 in_place sites and dump the MIR around each.

Runs the same command the artifact's producer runs, recovers the pre-injection MIR,
reproduces the site partition, and prints the forward instruction plus every later
wave-family instruction so the *later wave operation's action* can be read off.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PAPER = ROOT / "papers" / "Bennett_Compiler"
sys.path.insert(0, str(PAPER))

EXE = ROOT / "target" / "release" / "qslc.exe"

import measure_isa_gap as M  # noqa: E402


def main() -> int:
    doc = json.loads((PAPER / "ISA_GAP.json").read_text(encoding="utf-8"))
    # programs that carry at least one in_place site, in artifact order
    wanted = [(p["program"], p["source"]) for p in doc["programs"]
              if p.get("in_place")]
    print("programs with in_place sites: %d" % len(wanted))
    tmp = Path(tempfile.mkdtemp(prefix="t1_"))
    total = 0
    report = []
    for name, src in wanted:
        rel = src.replace("\\", "/")
        path = ROOT / rel
        if not path.exists():
            # try the resolver
            hits = M.resolve(name)
            if len(hits) != 1:
                print("!! cannot resolve %s (%d hits)" % (name, len(hits)))
                continue
            path = hits[0]
        mir_path = tmp / (name.replace(".", "_") + ".mir")
        rep, emitted, err, cmd = M.run_bennett(path, mir_path, False)
        assert err is None, (name, err)
        original = M.strip_pass_artifacts(emitted)
        sites = M.classify_sites(original, False)
        mine = {k: sum(1 for s in sites if s["outcome"] == k)
                for k in ("injected", "unencodable", "in_place", "skipped")}
        print("\n===== %s  (%s)  partition=%s  rust(inject=%d unenc=%d inp=%d skip=%d)"
              % (name, rel, mine, rep["injected"], rep["unencodable"],
                 rep["in_place"], rep["eligible"] - rep["injected"]
                 - rep["unencodable"] - rep["in_place"]))
        for s in sites:
            if s["outcome"] != "in_place":
                continue
            total += 1
            inst = original[s["index"]]
            print("  SITE #%d idx=%d %s func=%s dest=%s src1=%s src2=%s imm=%s"
                  % (total, s["index"], inst["op"], inst["func"], inst["dest"],
                     inst["src1"], inst["src2"], inst["imm"]))
            later = [(j, i) for j, i in enumerate(original) if j > s["index"]
                     and i["op"] in M.WAVE_FAMILY]
            if not later:
                print("      later wave ops: NONE  (!?)")
            for j, i in later:
                print("      +%d idx=%d %s func=%s dest=%s src1=%s src2=%s"
                      % (j - s["index"], j, i["op"], i["func"], i["dest"],
                         i["src1"], i["src2"]))
            report.append({
                "program": name, "source": rel, "site_ordinal": total,
                "index": s["index"], "op": inst["op"], "func": inst["func"],
                "dest": inst["dest"], "imm": inst["imm"],
                "later_wave_ops": [
                    {"index": j, "op": i["op"], "func": i["func"], "dest": i["dest"],
                     "src1": i["src1"], "src2": i["src2"]} for j, i in later],
            })
    print("\nTOTAL in_place sites found = %d (artifact says %d)"
          % (total, doc["summary"]["in_place_total"]))
    out = HERE / "t1_in_place_raw.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
