"""Compare a freshly measured ISA_GAP artifact against the pinned one, field by field."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "papers" / "Bennett_Compiler"

FIELDS = ["eligible_total", "injected_total", "unencodable_total", "in_place_total",
          "skipped_total", "programs_with_injection", "partition_disagreements"]


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main() -> int:
    pinned_name, new_path = sys.argv[1], sys.argv[2]
    a = load(PAPER / pinned_name)
    b = load(new_path)
    bad = 0
    print("pinned :", pinned_name)
    print("new    :", new_path)
    for f in FIELDS:
        x, y = a["summary"].get(f), b["summary"].get(f)
        flag = "   " if x == y else " <-- CHANGED"
        if x != y:
            bad += 1
        print("  summary.%-24s %-28s -> %-28s%s" % (f, x, y, flag))
    # per-program partition
    pa = {p["program"]: {k: p.get(k) for k in
                         ("eligible", "injected", "unencodable", "in_place", "skipped")}
          for p in a["programs"]}
    pb = {p["program"]: {k: p.get(k) for k in
                         ("eligible", "injected", "unencodable", "in_place", "skipped")}
          for p in b["programs"]}
    diff = {k: (pa.get(k), pb.get(k)) for k in set(pa) | set(pb) if pa.get(k) != pb.get(k)}
    print("  per-program partitions differing:", len(diff))
    for k, v in sorted(diff.items()):
        print("    %-28s %s -> %s" % (k, v[0], v[1]))
        bad += 1
    print("  realised_by_encoding:")
    ea = {e["opcode"]: e["sites"] for e in a.get("realised_by_encoding", [])}
    eb = {e["opcode"]: e["sites"] for e in b.get("realised_by_encoding", [])}
    print("    pinned:", ea)
    print("    new   :", eb)
    print()
    print("VERDICT:", "IDENTICAL" if bad == 0 else "%d FIELD(S) MOVED" % bad)
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
