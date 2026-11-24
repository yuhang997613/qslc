#!/usr/bin/env python3
"""run_mutants.py — replay the frozen v3.4 divergence on demand, defect by defect.

WHY THIS EXISTS
---------------
`A_vs_RTL = 1104/1143` is evidence in a frozen paper, not merely a bug report.  After
qis_rtl_v35 corrects the three defects that produce it, the number has to stay reproducible:
if the paper's number cannot be brought back on demand, the fix is not complete and the
finding has been destroyed rather than fixed.

HOW IT WORKS
------------
Each mutant in mutants.json restores ONE defect in a scratch copy of the corrected module
(qis_rtl_v35/qis_qext2.v), or is the frozen module itself.  The mutant is then handed to the
real harness through QSL_RTL_QEXT2, which compiles it in place of the extension module while
every other source stays the frozen one; EXT keeps the frozen as-coded readings, so
`RTL_vs_EXT` remains a transcription check and `A_vs_RTL` is model-versus-hardware.

The scratch copies are written under _scratch/ and never touch qis_rtl/ or qis_rtl_v35/.
Nothing is patched in place; "restore" is simply "do not run this script".

Usage:
    python qslc/tests/divergence_mutants/run_mutants.py            # all mutants
    python qslc/tests/divergence_mutants/run_mutants.py M-FROZEN-ALL
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HARNESS = ROOT / "papers" / "OOPSLA2027R1_QSL" / "extern" / "run_external_validation.py"
V35_SRC = ROOT / "qis_rtl_v35" / "qis_qext2.v"
SCRATCH = HERE / "_scratch"
ARTIFACTS = HERE / "artifacts"
LEDGER = HERE / "mutants.json"
SIGNATURE = HERE / "SIGNATURE.json"


def materialise(mutant: dict) -> Path:
    """Write the mutant's RTL source into scratch/ and return its path."""
    if mutant.get("source"):
        # A mutant that IS an existing tree file (the frozen module).  Referenced in place,
        # never copied, so the frozen bytes are what gets compiled.
        src = ROOT / mutant["source"]
        if not src.is_file():
            raise SystemExit("mutant %s: source missing: %s" % (mutant["id"], src))
        return src

    text = V35_SRC.read_text(encoding="utf-8")
    for patch in mutant["patches"]:
        find, repl = patch["find"], patch["replace"]
        n = text.count(find)
        if n != 1:
            raise SystemExit("mutant %s: patch anchor occurs %d times, expected 1:\n  %r"
                             % (mutant["id"], n, find[:110]))
        text = text.replace(find, repl, 1)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    out = SCRATCH / ("%s.v" % mutant["id"])
    out.write_text(text, encoding="utf-8", newline="")
    return out


def measured_counts(artifact: Path) -> dict:
    doc = json.loads(artifact.read_text(encoding="utf-8"))
    ac = doc["pairwise_agreement"]["agreement_counts"]
    by_op = doc["pairwise_agreement"]["model_A_vs_RTL_by_op"]
    agree_n, total_n = (int(x) for x in ac["A_vs_RTL"].split("/"))
    return {"agreement_counts": ac, "model_A_vs_RTL_by_op": by_op,
            "divergent_vectors_total": total_n - agree_n}


def run_mutant(m: dict) -> dict:
    src = materialise(m)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    artifact = ARTIFACTS / ("%s.json" % m["id"])
    env = dict(os.environ)
    for k in ("QSL_RTL_VARIANT",):
        env.pop(k, None)
    env["QSL_RTL_QEXT2"] = str(src)
    env["QSL_RTL_TAG"] = m["id"]
    env["QSL_ARTIFACT_NAME"] = str(artifact)
    proc = subprocess.run([sys.executable, str(HARNESS)], env=env, cwd=str(ROOT),
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=3600)
    if proc.returncode != 0 or not artifact.is_file():
        return {"id": m["id"], "ok": False, "error": "harness failed: %s"
                % ((proc.stderr or proc.stdout or "")[-900:])}

    got = measured_counts(artifact)
    exp = m["expected"]
    mismatches = []
    for key, want in exp.items():
        have = got["agreement_counts"].get(key)
        if have != want:
            mismatches.append("%s: expected %s, measured %s" % (key, want, have))
    n_exp = m.get("expected_divergent_vectors")
    n_got = got["divergent_vectors_total"]
    if n_exp is not None and n_exp != n_got:
        mismatches.append("divergent vectors: expected %d, measured %d" % (n_exp, n_got))
    return {"id": m["id"], "ok": not mismatches, "rtl_source": str(src),
            "artifact": str(artifact), "measured": got["agreement_counts"],
            "model_A_vs_RTL_by_op": got["model_A_vs_RTL_by_op"],
            "divergent_vectors_total": n_got, "expected": exp, "mismatches": mismatches}


def main() -> int:
    ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
    wanted = set(sys.argv[1:])
    mutants = [m for m in ledger["mutants"] if not wanted or m["id"] in wanted]
    if not mutants:
        raise SystemExit("no mutants selected (ids: %s)"
                         % ", ".join(m["id"] for m in ledger["mutants"]))

    print("qis_rtl unchanged check: qis_rtl/qis_qext2.v used in place, never written")
    results = []
    for m in mutants:
        print("\n=== %s: %s" % (m["id"], m["defect"]))
        r = run_mutant(m)
        results.append(r)
        if not r.get("ok"):
            print("  FAIL")
            for mm in r.get("mismatches", [r.get("error", "?")]):
                print("    %s" % mm)
        else:
            print("  PASS  A_vs_RTL=%s  RTL_vs_EXT=%s  divergent=%d"
                  % (r["measured"]["A_vs_RTL"], r["measured"]["RTL_vs_EXT"],
                     r["divergent_vectors_total"]))

    total = len(results)
    passed = sum(1 for r in results if r.get("ok"))
    out = {"schema": "weave_summer.qsl_divergence_mutants_signature/v1",
           "ledger": "qslc/tests/divergence_mutants/mutants.json",
           "harness": "papers/OOPSLA2027R1_QSL/extern/run_external_validation.py",
           "mutants_expected": total, "mutants_passed": passed,
           "verdict": "PASS" if passed == total else "FAIL",
           "results": results}
    SIGNATURE.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    print("\n%d/%d mutants reproduced their recorded signature -- %s"
          % (passed, total, out["verdict"]))
    print("signature written: %s" % SIGNATURE)
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
