#!/usr/bin/env python3
"""T3: is the `qft`/`qq` inverse pair a *state restoration* at the corpus's operand shape?

WHY THIS EXISTS
---------------
T1 (qslc/tests/isa_gap_probe/T1_LIVENESS.json) shows that four of the 14 in-place refusals --
the three `qft` sites and the one `qq` site -- are refused by a test that keys on the MIR
opcode, even though the operation writes no psi at all.  That makes the *confinement* refusal
mis-attributed.  It does not follow that the site is realisable: the site is refused for some
reason or it is not, and the reason has to be measured rather than argued.

The rule the repository already uses for this question is stated in the proposal's own cost
model (inverse_surface/cost/COST_MODEL.md:87, about the `qq` row):

    "As a write to the destination the arm is a copy: the destination's pre-value is not a
     function of any surviving register, so under the rule the two papers now use it is
     classified 'no inverse', not 'opcode suffices'."

This probe applies that rule by measurement.  For each operand shape it runs

    seed the destination and the source, run the forward, run the proposed inverse

and asks whether the destination register is back to the value it held *before* the forward --
which is what "uncompute" means and what the Bennett construction requires of an ancilla.

The shapes are:
  * `corpus`   -- what the compiler actually emits and injects: the inverse takes the forward's
                  SOURCE as its rs1 (`rev.src1 = fwd.src1`, see mir.rs `carry_inverse_state`);
  * `inplace`  -- the shape whose inverse exists at all: the forward writes what it reads
                  (`dest == src1`), so `d := d*f` is undone by `d := d*f^-1`;
  * `func`     -- the round-trip the proposal measures (`inverse_surface/`,
                  measure_rev_ext_roundtrip.py): `QFT rd=2 rs1=1` then `QFT_INV rd=1 rs1=2`.
                  This recovers the forward's *input* from its *output*; it never writes the
                  register the forward destroyed, so it cannot be a state restoration.

Output: T3_INVERSE_SHAPE.json in this directory.

Usage:
    python qslc/tests/isa_gap_probe/t3_inverse_shape.py
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "qslc" / "tests" / "independent_sim"))
import qis2  # noqa: E402

EXE = ROOT / "target" / "release" / "qslc.exe"

OP_QQ, OP_QFT = 0x00, 0x04
OP_QFT_INV = 0x96
OP_TTC, OP_MSP = 0x30, 0x20


def enc(op: int, rd: int = 0, rs1: int = 0, rs2: int = 0, imm: int = 0) -> int:
    return ((imm & 0xFFF) << 20) | ((rs2 & 0xF) << 16) | ((rs1 & 0xF) << 12) \
        | ((rd & 0xF) << 8) | (op & 0xFF)


def li(rd: int, value: int) -> list:
    """gpr[rd] = value out of existing encodings only (TTC zero seed + MSP)."""
    words = [enc(OP_TTC, rd, 0, 0, 0)]
    if value:
        words += qis2.encode_inst("msp", rd=rd, rs1=rd, imm=value)
    return words


def run(words: list, tmp: Path, tag: str, ext: bool = True):
    path = tmp / (re.sub(r"[^A-Za-z0-9_.-]", "_", tag)[:80] + ".qis2")
    path.write_bytes(qis2.build_image(words))
    cmd = [str(EXE), "sim", str(path), "--dump"]
    if ext:
        cmd += ["--isa", "rev-ext"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    t = (r.stdout or "") + (r.stderr or "")
    gpr = {int(m.group(1)): int(m.group(2), 16)
           for m in re.finditer(r"r(\d+)=0x([0-9a-fA-F]{8})", t)}
    return {"rc": r.returncode, "gpr": gpr,
            "refusal": (re.search(r"ERROR: (.*)", t).group(1) if r.returncode else None)}


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="t3_shape_"))
    A, X = 5, 1                      # destination's pre-value, forward's source value
    rows = []

    def case(name, fwd, inv, shape, dest, want_restored, note):
        pre = run(li(dest, A) + li(3, X), tmp, name + "_pre")
        rt = run(li(dest, A) + li(3, X) + fwd + inv, tmp, name + "_rt")
        rows.append({
            "case": name, "shape": shape,
            "forward_words": ["0x%08X" % w for w in fwd],
            "inverse_words": ["0x%08X" % w for w in inv],
            "destination_register": "r%d" % dest,
            "destination_pre_value": A, "forward_source_value": X,
            "destination_after_roundtrip": rt["gpr"].get(dest),
            "exit_code": rt["rc"], "refusal": rt["refusal"],
            "state_restored": rt["gpr"].get(dest) == pre["gpr"].get(dest),
            "note": note,
        })
        _ = want_restored
        return rows[-1]

    # ── qft 0x04 / OP_QFT_INV 0x96, f = 3 (the corpus's operand: imm = 2) ──
    case("qft corpus shape: QFT rd=1 rs1=3 ; QFT_INV rd=1 rs1=3",
         [enc(OP_QFT, 1, 3, 0, 2)], [enc(OP_QFT_INV, 1, 3, 0, 2)],
         "corpus (inverse takes the forward's SOURCE)",
         1, False,
         "this is what mir.rs carry_inverse_state wires: rev.src1 = fwd.src1.  r1 ends at X, "
         "not at its pre-value A, so the destination is not restored")
    case("qft corpus shape with the operand the state rule would want: "
         "QFT rd=1 rs1=3 ; QFT_INV rd=1 rs1=1",
         [enc(OP_QFT, 1, 3, 0, 2)], [enc(OP_QFT_INV, 1, 1, 0, 2)],
         "corpus, inverse re-wired to read the destination",
         1, False,
         "even reading the destination (r1 = X*f -> r1*f^-1 = X) does not restore r1: the "
         "forward write is a function of r3 alone, so r1's pre-value is unrecoverable")
    case("qft in-place shape: QFT rd=1 rs1=1 ; QFT_INV rd=1 rs1=1",
         [enc(OP_QFT, 1, 1, 0, 2)], [enc(OP_QFT_INV, 1, 1, 0, 2)],
         "in-place (dest == src1)", 1, True,
         "the only shape whose inverse exists: the forward reads what it writes, so "
         "r1*f*f^-1 = r1 exactly.  No corpus site has this shape")
    rows.append(dict(case="qft functional round trip (the proposal's own form): "
                          "QFT rd=2 rs1=1 ; QFT_INV rd=1 rs1=2",
                     shape="func", **{k: v for k, v in run(
                         li(1, X) + [enc(OP_QFT, 2, 1, 0, 2), enc(OP_QFT_INV, 1, 2, 0, 2)],
                         tmp, "qft_func").items() if k in ("rc", "refusal")},
                     destination_register="r1",
                     destination_after_roundtrip=run(
                         li(1, X) + [enc(OP_QFT, 2, 1, 0, 2), enc(OP_QFT_INV, 1, 2, 0, 2)],
                         tmp, "qft_func2")["gpr"].get(1),
                     note="recovers the forward's INPUT from its OUTPUT into r1, which the "
                          "forward never wrote: r1 is unchanged because nothing changed it.  "
                          "It is the functional inverse f^-1 . f = id, not an uncompute"))

    # ── qq 0x00 / OP_QQ 0x00 (self-inverse row) ──
    case("qq corpus shape: QQ rd=1 rs1=3 ; QQ rd=1 rs1=3",
         [enc(OP_QQ, 1, 3)], [enc(OP_QQ, 1, 3)],
         "corpus (dest != src1: a copy)", 1, False,
         "the forward destroys r1's pre-value; re-executing the copy is a no-op, so r1 ends "
         "at X, not at A -- exactly what COST_MODEL.md:87 already records")
    case("qq in-place shape: QQ rd=1 rs1=1",
         [enc(OP_QQ, 1, 1)], [enc(OP_QQ, 1, 1)],
         "in-place (dest == src1)", 1, True,
         "the self-copy is the identity, so it is trivially its own inverse.  No corpus site "
         "has this shape")

    fields = ["corpus", "func", "inplace"]
    summary = {
        "sites_shapes_measured": len(rows),
        "corpus_shape_restores_state": any(r["state_restored"]
                                           for r in rows if r["shape"].startswith("corpus")),
        "inplace_shape_restores_state": all(r["state_restored"]
                                           for r in rows if r["shape"] == "inplace"),
        "by_shape": {s: {"n": sum(1 for r in rows if r["shape"].startswith(s)),
                         "restored": sum(1 for r in rows if r["shape"].startswith(s)
                                         and r.get("state_restored"))}
                     for s in fields},
        "corpus_operand_shapes_in_the_14_in_place_sites": {
            "qft": "3 sites, all dest != src1 (qsl_gate_pass.qs idx 3: %r3 vs a; qsl_gate_v2.qs "
                   "and qsl_gate_v3.qs idx 0: %r1 vs in0)",
            "qq": "1 site, dest != src1 (test_full_stack.qs idx 1: %r1 vs %r2)",
        },
    }
    out = {
        "schema": "weave_summer.bennett.t3_inverse_shape/v1",
        "question": ("At the operand shape the corpus's qft/qq sites actually have, does the "
                     "proposed inverse restore the destination's pre-value?"),
        "rule": ("the rule the repository already applies to the qq row, "
                 "inverse_surface/cost/COST_MODEL.md:87: the destination's pre-value must be a "
                 "function of the surviving registers"),
        "summary": summary,
        "cases": rows,
    }
    (HERE / "T3_INVERSE_SHAPE.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 100)
    print("  T3: does the qft/qq pair restore the destination at the corpus's operand shape?")
    print("=" * 100)
    for r in rows:
        print()
        print("CASE  %s" % r["case"])
        print("      shape=%-42s dest=%s pre=A=%s src=X=%s"
              % (r.get("shape"), r.get("destination_register"), A, X))
        print("      after round trip: %s   exit=%s"
              % (r.get("destination_after_roundtrip"), r.get("exit_code")))
        print("      state_restored = %s" % r.get("state_restored"))
    print()
    print("-" * 100)
    print("corpus-shape restores state : %s" % summary["corpus_shape_restores_state"])
    print("in-place-shape restores all : %s" % summary["inplace_shape_restores_state"])
    print("wrote", HERE / "T3_INVERSE_SHAPE.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
