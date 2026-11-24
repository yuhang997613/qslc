#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_frontend_reach.py — the six front-end mappings the coverage table used to call refused.

Why this file exists
--------------------
Paper B's coverage table (papers/OOPSLA2027R1_QSL/parts/app_tables.tex, `tab:coverage`) names
39 source surfaces across ten algorithm families.  Seven of them were unreachable from the
source surface: the compiler answered

    ERROR: [HIR] unsupported operation '<name>' for QIS2 backend (no front-end mapping for this call)

for `ewadd`, `ewmul`, `ewsum`, `wconv2d`, `wpool2d`, `wnorm2d` and `dot`.  Six of the seven
were missing only from the HIR name table: the ISA carries their encodings (0xC0/0xC1/0xC2 for
the 2-D window family, 0xD0/0xD1/0xD2 for the elementwise family), `qis_rtl/qis_wave_unit.v`
executes them, the Rust simulator mirrors that unit formula for formula, and `lir.rs` already
resolved every one of those names.  This script is the evidence for the six that were wired up.

What is checked, and against what
---------------------------------
**Positive**: a real program per surface is compiled, executed by `qslc sim --dump` on a seeded
wave field (`QSL_SIM_PSI`), and the executed field / scalar is compared against the formulas of
`qis_rtl/qis_wave_unit.v` transcribed here — 0 LSB, every lane.  The model is written from the
RTL, not from the simulator, so agreement is evidence and not a tautology.  One composed program
runs all six in one pipeline, which is what makes "the names compose in source order" measurable.

**Negative**: two refusals per surface, with the reason and the source position it carries —
a wrong argument count (HIR) and a constant where the field belongs (MIR).  A surface that
accepts anything is not a mapping, it is the defect this paper is about.

The one divergence found while writing this, recorded rather than smoothed over
------------------------------------------------------------------------------------
For `ewadd`/`ewmul` the RTL assigns only the `re` lanes of its output and leaves `psi_im_out` at
the module's default of all zeros while asserting `write_psi`, and `write_psi` gates the write of
*both* arrays (qis_rtl/qis_pipeline.v:836-840).  So the hardware zeroes the 16 `im` lanes of an
EWADD/EWMUL, while all three software implementations (qslc's `sim.rs`, `indep/isa_ref.py`) leave
`im` untouched.  The `re` lanes — the defined result — agree everywhere, and this script asserts
those.  The `im` lanes are recorded as a measured divergence in the JSON under
`known_divergence` instead of being asserted either way: `qis_rtl/**` is not this session's to
edit, and silently choosing one side is what the paper argues against.

Usage
    python qslc/tests/frontend_reach/run_frontend_reach.py
Exit status is non-zero if any positive value, negative refusal or position check fails.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
QSL = ROOT / "target" / "release" / "qslc.exe"
PROGRAMS = HERE / "programs"
BUILD = HERE / "build"
OUT = HERE / "FRONTEND_REACH.json"

MASK16 = 0xFFFF
MASK32 = 0xFFFFFFFF
GRID = 4
LANES = 16


# ---------------------------------------------------------------------------------------
# the RTL's own formulas, transcribed from qis_rtl/qis_wave_unit.v
# ---------------------------------------------------------------------------------------
def rtl_wconv2d(re, im):
    """`2'd0` WCONV2D: 3x3 wrap-around sum of the re lanes, im passed through."""
    out_re, out_im = [0] * LANES, [0] * LANES
    for gy in range(GRID):
        for gx in range(GRID):
            acc = 0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    sy = (gy + dy + GRID) % GRID
                    sx = (gx + dx + GRID) % GRID
                    acc += re[sy * GRID + sx]
            out_re[gy * GRID + gx] = acc & MASK16
            out_im[gy * GRID + gx] = im[gy * GRID + gx]
    return out_re, out_im


def rtl_wpool2d(re, im):
    """`2'd1` WPOOL2D: 2x2 blocks, re takes the max, im the average; the block's top-left
    lane receives the result and every other lane is the module default, i.e. zero."""
    out_re, out_im = [0] * LANES, [0] * LANES
    for gy in (0, 2):
        for gx in (0, 2):
            m_re, acc_im = 0, 0
            for dy in (0, 1):
                for dx in (0, 1):
                    v = re[(gy + dy) * GRID + (gx + dx)]
                    if v > m_re:
                        m_re = v
                    acc_im += im[(gy + dy) * GRID + (gx + dx)]
            out_re[gy * GRID + gx] = m_re & MASK16
            out_im[gy * GRID + gx] = (acc_im >> 2) & MASK16
    return out_re, out_im


def rtl_wnorm2d(re, im):
    """`2'd2` WNORM2D: scale = (0x10000 << 8) / sum(re^2), applied as (lane * scale) >> 8.
    A zero field has no scale and keeps its value."""
    norm = sum(r * r for r in re) & MASK32
    if norm == 0:
        return list(re), list(im)
    scale = (0x10000 << 8) // norm
    return ([((r * scale) >> 8) & MASK16 for r in re],
            [((i * scale) >> 8) & MASK16 for i in im])


def rtl_ewadd(re, im):
    """EWOP `2'd0`: out_re = (re + im), and out_im is the module default, i.e. all zeros --
    the arm assigns only psi_re_out while asserting write_psi, which gates both arrays.
    The independent RTL-side model agrees: tests/test_qis_wave_unit.py::ref_ewadd returns
    `([...], [0] * N)`.  See `known_divergence` in the output for what the software models do."""
    return [(r + i) & MASK16 for r, i in zip(re, im)], [0] * LANES


def rtl_ewmul(re, im):
    """EWOP `2'd1`: out_re = (re * im) >> 8, 32-bit product then the slice; out_im as above."""
    return [((r * i) >> 8) & MASK16 for r, i in zip(re, im)], [0] * LANES


def rtl_ewsum(re, im):
    """EWOP `2'd2`: the reduction writes the GPR, not the field."""
    return sum(re) & MASK32


# ---------------------------------------------------------------------------------------
# seeds and cases
# ---------------------------------------------------------------------------------------
def seed_re(base, step):
    return [(base + step * i) & MASK16 for i in range(LANES)]


def seed_im(base, step):
    return [(base + step * i) & MASK16 for i in range(LANES)]


# Each entry: surface, program, the seed the field starts from, and what the RTL predicts.
# The seeds differ per surface because one field cannot be interesting for a windowed sum, a
# 2x2 max, a norm that divides by sum(re^2) and a product shifted right by eight at once.
SEED_A = (seed_re(300, 37), seed_im(40, 11))     # magnitudes: products survive >> 8
SEED_B = (seed_re(60, 1), seed_im(9, 3))         # sum(re^2) near 2^16: wnorm2d has a scale
SEED_Z = (seed_re(0, 1), seed_im(8, 11))        # makes the composed EW chain's value non-trivial
                                                # and the recorded im-lane divergence visible

POSITIVES = [
    # surface, program, seed, expectation (kind, op)
    ("wconv2d", "wconv2d_field.qsl", SEED_A, ("field", rtl_wconv2d)),
    ("wpool2d", "wpool2d_field.qsl", SEED_A, ("field", rtl_wpool2d)),
    ("wnorm2d", "wnorm2d_field.qsl", SEED_B, ("field", rtl_wnorm2d)),
    ("ewadd", "ewadd_field.qsl", SEED_A, ("field", rtl_ewadd)),
    ("ewmul", "ewmul_field.qsl", SEED_A, ("field", rtl_ewmul)),
    ("ewsum", "ewsum_field.qsl", SEED_A, ("gpr", rtl_ewsum)),
]


def chain_model(re, im):
    """The composed six-op program, under the RTL's own semantics for every step."""
    re, im = rtl_wconv2d(re, im)
    re, im = rtl_wpool2d(re, im)
    re, im = rtl_wnorm2d(re, im)
    re, im = rtl_ewadd(re, im)
    re, im = rtl_ewmul(re, im)
    return rtl_ewsum(re, im)


def wave2d_chain_model(re, im):
    """The 2-D chain (`wave2d_chain.qsl`): convolution, pooling, normalisation, reduction.
    Every step of this chain is one where the RTL and both software models agree, so this
    model is asserted exactly and has no divergence to attribute."""
    re, im = rtl_wconv2d(re, im)
    re, im = rtl_wpool2d(re, im)
    re, im = rtl_wnorm2d(re, im)
    return rtl_ewsum(re, im)


def _sw_ewadd(re, im):
    """What sim.rs and isa_ref.py do for EWADD: the re lanes change, im is left alone."""
    return [(r + i) & MASK16 for r, i in zip(re, im)], list(im)


def _sw_ewmul(re, im):
    """What sim.rs and isa_ref.py do for EWMUL: the re lanes change, im is left alone."""
    return [((r * i) >> 8) & MASK16 for r, i in zip(re, im)], list(im)


def software_chain_model(re, im):
    """The six-op chain as the software models would compute it, for attribution only.
    It is never used to excuse a mismatch: the executed value must equal this model, and
    when the RTL's value differs the difference is recorded as a measured divergence."""
    re, im = rtl_wconv2d(re, im)
    re, im = rtl_wpool2d(re, im)
    re, im = rtl_wnorm2d(re, im)
    re, im = _sw_ewadd(re, im)
    re, im = _sw_ewmul(re, im)
    return rtl_ewsum(re, im)


# ---------------------------------------------------------------------------------------
# refusals that must survive: two per surface, each with a reason and a source position
# ---------------------------------------------------------------------------------------
def neg_src(call, line=3):
    """A program whose statement at `line` is `call`."""
    return ("fn main() {\n"
            "    let q: wave = qq(0);\n"
            f"    let s: wave = {call};\n"
            "    barrier;\n"
            "    return s;\n"
            "}\n")


def neg_src2(call, line=3):
    """Same, for a call taking two fields."""
    return ("fn main() {\n"
            "    let q: wave = qq(0);\n"
            "    let k: wave = qq(1);\n"
            f"    let s: wave = {call};\n"
            "    barrier;\n"
            "    return s;\n"
            "}\n")


WINDOW_SHAPE = {
    "wconv2d": "the 2-D convolution window is fixed by the executing unit (3x3, wrap-around)",
    "wpool2d": "the 2-D pooling window is fixed by the executing unit (2x2)",
    "wnorm2d": "the 2-D normalisation covers the whole field, as the executing unit defines it",
}
EW_SHAPE = ("it combines the wave field's own re and im components lane by lane, "
            "as the executing unit defines it")

SURFACES = ["wconv2d", "wpool2d", "wnorm2d", "ewadd", "ewmul", "ewsum"]

NEGATIVES = []
for _s in SURFACES:
    _shape = WINDOW_SHAPE.get(_s, EW_SHAPE)
    NEGATIVES.append((_s, "arity-underflow", neg_src(f"{_s}()"), 3,
                      f"wrong number of arguments for '{_s}': expected 1, got 0"))
    NEGATIVES.append((_s, "arity-overflow", neg_src(f"{_s}(q, 1)"), 3,
                      f"wrong number of arguments for '{_s}': expected 1, got 2"))
    NEGATIVES.append((_s, "constant-operand", neg_src(f"{_s}(1)"), 3,
                      f"[MIR] '{_s}' carries no immediate operand: {_shape}, so the constant 1 "
                      f"has no operand field to be read from"))
# `dot` has no front-end change to make: the parser absorbs it (see the fixture). Its honest
# boundary is that the lane-expanding lowering needs statically known lanes.
NEGATIVES.append(("dot", "no-static-lanes", neg_src2("dot(q, k)"), 4,
                  "dot product with unknown lanes"))


# ---------------------------------------------------------------------------------------
# running the compiler
# ---------------------------------------------------------------------------------------
def run(cmd, env=None):
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env, timeout=300, cwd=str(ROOT))
    norm = lambda s: (s or "").replace("\r\n", "\n").replace("\r", "\n")
    return p.returncode, norm(p.stdout), norm(p.stderr)


PSI_RE = re.compile(r"psi\[\s*(\d+)\]:\s+re=0x([0-9A-Fa-f]{4})\s+im=0x([0-9A-Fa-f]{4})")
R0_RE = re.compile(r"\br0=0x([0-9A-Fa-f]{8})")


def simulate(qis2, re, im):
    env = dict(os.environ)
    env["QSL_SIM_PSI"] = ",".join("%d:%d" % (r & MASK16, i & MASK16) for r, i in zip(re, im))
    code, out, err = run([QSL, "sim", qis2, "--dump"], env=env)
    psi_re = [None] * LANES
    psi_im = [None] * LANES
    for idx, r_hex, i_hex in PSI_RE.findall(out):
        psi_re[int(idx)] = int(r_hex, 16)
        psi_im[int(idx)] = int(i_hex, 16)
    m = R0_RE.search(out)
    return {"exit": code, "re": psi_re, "im": psi_im,
            "r0": int(m.group(1), 16) if m else None,
            "seeded": "seeded 16 PSI lane(s)" in out,
            "stderr": err.strip()[-300:]}


def main():
    BUILD.mkdir(parents=True, exist_ok=True)
    if not QSL.exists():
        raise SystemExit("qslc release binary missing: %s (run cargo build -p qslc --release)"
                         % QSL)
    result = {
        "note": ("the six front-end mappings that made tab:coverage's refused surfaces reachable; "
                 "positive cases compare the executed field against the formulas of "
                 "qis_rtl/qis_wave_unit.v transcribed in this file, negative cases require a refusal "
                 "with a reason and a source position"),
        "compiler_under_test": {
            "path": str(QSL.relative_to(ROOT)).replace("\\", "/"),
            # The invocation, not just the path, identifies this binary: `cargo build --release`
            # (whole workspace) and `cargo build --release -p qslc` produce DIFFERENT but equally
            # reproducible binaries at the SAME path, because cargo hashes -C metadata per
            # unit-graph context.  A digest without its command is ambiguous.
            "command": ("cargo build --release  (whole workspace; `cargo build --release -p qslc` "
                        "yields a DIFFERENT but equally reproducible binary at this same path -- "
                        "cargo hashes -C metadata per unit-graph context)"),
            "sha256": hashlib.sha256(QSL.read_bytes()).hexdigest().upper(),
        },
        "positive": [],
        "negative": [],
        "known_divergence": None,
        "surfaces": {},
    }
    failures = []
    divergence_observations = []

    def fail(what, detail):
        failures.append("%s: %s" % (what, detail))

    # ---- positive: compiled, executed, and equal to the RTL formula ----
    for surface, prog, (sre, sim_), (kind, model) in POSITIVES:
        src = PROGRAMS / prog
        qis2 = BUILD / (src.stem + ".qis2")
        if qis2.exists():
            qis2.unlink()
        code, out, err = run([QSL, "compile", src, "-o", qis2])
        rec = {"surface": surface, "program": str(src.relative_to(ROOT)).replace("\\", "/"),
               "compiler_exit": code,
               "diagnostic": next((l.strip() for l in (out + err).splitlines() if "ERROR" in l), ""),
               "seed_re": sre, "seed_im": sim_}
        if code != 0 or not qis2.exists():
            rec["verdict"] = "not_accepted"
            fail(surface, "not accepted: %s" % rec["diagnostic"])
            result["positive"].append(rec)
            continue
        got = simulate(qis2, sre, sim_)
        rec.update({"seeded": got["seeded"], "sim_exit": got["exit"], "r0": got["r0"]})
        if kind == "field":
            want_re, want_im = model(sre, sim_)
            rec["re_matches_rtl"] = got["re"] == want_re
            rec["im_matches_rtl"] = got["im"] == want_im
            if not rec["re_matches_rtl"]:
                fail(surface, "re lanes differ from the RTL formula: got %s want %s"
                     % (got["re"], want_re))
            if not rec["im_matches_rtl"] and surface not in ("ewadd", "ewmul"):
                fail(surface, "im lanes differ from the RTL formula: got %s want %s"
                     % (got["im"], want_im))
            rec["expected_re"] = want_re
            rec["expected_im"] = want_im
            rec["executed_re"] = got["re"]
            rec["executed_im"] = got["im"]
            # The assertion this case makes must be scoped exactly: for EWADD/EWMUL the RTL and
            # the software models disagree about the im lanes, so those lanes are asserted for
            # neither side -- they are recorded in `known_divergence`.  Everything else is a
            # full lane-by-lane assertion against the RTL.
            rec["asserted"] = ("all 16 re and im lanes against qis_rtl/qis_wave_unit.v"
                               if surface not in ("ewadd", "ewmul")
                               else "the 16 re lanes against qis_rtl/qis_wave_unit.v; the 16 im "
                                    "lanes are asserted for neither side, see known_divergence")
            rec["verdict"] = ("PASS" if rec["re_matches_rtl"]
                              and (rec["im_matches_rtl"] or surface in ("ewadd", "ewmul"))
                              else "FAIL")
        else:
            want = model(sre, sim_)
            rec["expected_r0"] = want
            rec["r0_matches_rtl"] = got["r0"] == want
            if not rec["r0_matches_rtl"]:
                fail(surface, "reduction differs: got %s want %s" % (got["r0"], want))
            rec["verdict"] = "PASS" if rec["r0_matches_rtl"] else "FAIL"
        result["positive"].append(rec)

    # ---- positive: two composed pipelines ----
    # The 2-D chain is the strong one: every step of it agrees between the RTL and both
    # software models, so its composed scalar is asserted to the RTL formula exactly.  The
    # six-op chain is the completeness one -- it runs every newly wired name in one program --
    # and its value is attributed to both models, because EWADD/EWMUL's im lanes are exactly
    # where the RTL and the software models part company (see `known_divergence`).
    for label, prog, (sre, sim_), want_rtl, want_sim in (
            ("wconv2d+wpool2d+wnorm2d+ewsum", "wave2d_chain.qsl", SEED_B,
             wave2d_chain_model, wave2d_chain_model),
            ("wconv2d+wpool2d+wnorm2d+ewadd+ewmul+ewsum", "wave_extension_chain.qsl", SEED_Z,
             chain_model, software_chain_model)):
        src = PROGRAMS / prog
        qis2 = BUILD / (src.stem + ".qis2")
        if qis2.exists():
            qis2.unlink()
        code, out, err = run([QSL, "compile", src, "-o", qis2])
        chain = {"surface": label, "program": str(src.relative_to(ROOT)).replace("\\", "/"),
                 "compiler_exit": code,
                 "diagnostic": next((l.strip() for l in (out + err).splitlines() if "ERROR" in l), ""),
                 "seed_re": sre, "seed_im": sim_}
        if code != 0 or not qis2.exists():
            chain["verdict"] = "not_accepted"
            fail(label, "not accepted: %s" % chain["diagnostic"])
            result["positive"].append(chain)
            continue
        got = simulate(qis2, sre, sim_)
        rtl_value, sim_value = want_rtl(sre, sim_), want_sim(sre, sim_)
        chain.update({"sim_exit": got["exit"], "r0": got["r0"],
                      "expected_r0_rtl": rtl_value, "expected_r0_software_models": sim_value,
                      "r0_matches_rtl": got["r0"] == rtl_value,
                      "r0_matches_software_models": got["r0"] == sim_value})
        if not chain["r0_matches_software_models"]:
            fail(label, "composed reduction matches no model: got %s, RTL %s, software %s"
                 % (got["r0"], rtl_value, sim_value))
        if rtl_value != sim_value:
            divergence_observations.append({
                "program": chain["program"], "executed": got["r0"],
                "rtl_would_compute": rtl_value, "software_models_compute": sim_value,
                "note": ("this program chains EWADD into EWMUL, so the im lanes the two sides "
                         "disagree about reach the defined result rather than staying unread")})
        chain["verdict"] = "PASS" if chain["r0_matches_software_models"] else "FAIL"
        result["positive"].append(chain)

    # ---- `dot`, which needed no front-end change ----
    src = PROGRAMS / "dot_vector4.qsl"
    qis2 = BUILD / (src.stem + ".qis2")
    if qis2.exists():
        qis2.unlink()
    code, out, err = run([QSL, "compile", src, "-o", qis2])
    dot = {"surface": "dot", "program": str(src.relative_to(ROOT)).replace("\\", "/"),
           "compiler_exit": code, "expected_r0": 20, "form": "dot(float4, float4)"}
    if code != 0 or not qis2.exists():
        dot["verdict"] = "not_accepted"
        fail("dot", "not accepted")
    else:
        got = simulate(qis2, [0] * LANES, [0] * LANES)
        dot.update({"sim_exit": got["exit"], "r0": got["r0"], "r0_matches_expected": got["r0"] == 20})
        if not dot["r0_matches_expected"]:
            fail("dot", "dot(1,2,3,4 . 4,3,2,1) returned %s, want 20" % got["r0"])
        dot["verdict"] = "PASS" if dot["r0_matches_expected"] else "FAIL"
    result["positive"].append(dot)

    # ---- negative: refused, with the reason and the position ----
    for surface, kind, text, line, want_msg in NEGATIVES:
        p = BUILD / ("neg_%s_%s.qsl" % (surface, kind.replace("-", "_")))
        p.write_text(text, encoding="utf-8")
        qis2 = BUILD / ("neg_%s_%s.qis2" % (surface, kind.replace("-", "_")))
        if qis2.exists():
            qis2.unlink()
        code, out, err = run([QSL, "compile", p, "-o", qis2])
        blob = (out or "") + (err or "")
        message = next((l.strip() for l in blob.splitlines() if "ERROR" in l), "")
        m = re.search(r"at line (\d+), col (\d+)", message)
        rec = {"surface": surface, "kind": kind, "source": text,
               "compiler_exit": code, "reason_expected": want_msg,
               "reason_present": want_msg in message,
               "position": {"line": int(m.group(1)), "col": int(m.group(2))} if m else None,
               "diagnostic": message}
        rec["refused"] = code != 0
        rec["position_correct"] = rec["position"] == {"line": line, "col": 0}
        rec["verdict"] = ("PASS" if rec["refused"] and rec["reason_present"]
                          and rec["position_correct"] else "FAIL")
        if rec["verdict"] != "PASS":
            fail("%s/%s" % (surface, kind),
                 "refused=%s reason=%s position=%s :: %s"
                 % (rec["refused"], rec["reason_present"], rec["position"], message))
        result["negative"].append(rec)

    # ---- the divergence the value check exposed, recorded not smoothed ----
    ews = [r for r in result["positive"] if r.get("surface") in ("ewadd", "ewmul")
           and "im_matches_rtl" in r]
    if ews and any(not r["im_matches_rtl"] for r in ews):
        result["known_divergence"] = {
            "where": "the im lanes of EWADD (0xD0) and EWMUL (0xD1)",
            "rtl": ("qis_wave_unit.v assigns only psi_re_out in the EWOP arms and leaves psi_im_out at "
                    "the module default of all zeros while asserting write_psi; write_psi gates the "
                    "write of both arrays (qis_pipeline.v:836-840), so the hardware zeroes all 16 im "
                    "lanes. The RTL-side independent model agrees: "
                    "tests/test_qis_wave_unit.py::ref_ewadd/ref_ewmul return ([...], [0]*N)"),
            "software": ("qslc/src/sim.rs exec_ewadd/exec_ewmul and indep/isa_ref.py both leave the im "
                         "lanes untouched, and sim.rs's unit test asserts that they are untouched"),
            "scope": ("the re lanes, which are the defined result, agree across all four artefacts; "
                      "these tests assert those and record this instead of choosing a side. qis_rtl/** "
                      "is outside this change's writable area and the Rust simulator's behaviour is "
                      "pinned by the contract and crosscheck runs, so neither side is edited here"),
            "reachable_before_this_change": ("yes -- the graphics dialect already emitted EWMUL/EWADD "
                                             "through wrt/wcb/wdepth, so this is not introduced by "
                                             "the six mappings"),
            "im_lanes_observed": {r["surface"]: {"executed": r["executed_im"],
                                                 "rtl_would_write": r["expected_im"],
                                                 "software_writes": "the input im lanes, unchanged"}
                                  for r in ews},
            "observed_effect_on_a_composed_program": divergence_observations,
        }
        if divergence_observations:
            result["known_divergence"]["summary"] = (
                "the divergence is not confined to lanes nothing reads: where an EWADD is chained "
                "into an EWMUL, the im lanes reach the defined result, and the two sides give "
                "different scalars (recorded per program above)")

    # ---- the surface tally this evidence covers ----
    result["surfaces"] = {
        "wired_by_this_change": SURFACES,
        "already_reachable_verified_here": ["dot"],
        "positive_cases": len([r for r in result["positive"] if r["verdict"] == "PASS"]),
        "negative_cases": len([r for r in result["negative"] if r["verdict"] == "PASS"]),
        "assertion_scope": ("a PASS here means the executed value equals the RTL formula for every "
                            "lane the RTL defines, except where known_divergence names a lane set "
                            "the two sides disagree about; no case asserts a value for a lane set "
                            "in that list"),
    }
    result["verdict"] = "PASS" if not failures else "FAIL"
    result["failures"] = failures
    OUT.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")

    for r in result["positive"]:
        print("  %-4s %-46s %s" % (r["verdict"], r["surface"], r.get("diagnostic", "")))
    for r in result["negative"]:
        print("  %-4s %-46s %s" % (r["verdict"], "%s/%s" % (r["surface"], r["kind"]),
                                   r["position"]))
    print("\nfront-end reachability: %d positive, %d negative, %d failed"
          % (len(result["positive"]), len(result["negative"]), len(failures)))
    if result["known_divergence"]:
        print("  RECORDED DIVERGENCE: %s" % result["known_divergence"]["where"])
        for obs in divergence_observations:
            print("    %s: executed %s; the RTL's im lanes would make it %s (software models %s)"
                  % (obs["program"], obs["executed"], obs["rtl_would_compute"],
                     obs["software_models_compute"]))
        print("    see FRONTEND_REACH.json:known_divergence")
    print("written: %s" % OUT)
    for f in failures:
        print("  FAIL %s" % f)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
