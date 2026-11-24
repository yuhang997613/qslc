#!/usr/bin/env python3
"""T1: what does the later wave operation actually do, for each of the 14 in_place sites?

THE QUESTION
------------
`BennettPass::resource_is_dead_after` (qslc/src/mir.rs:2031) answers "does any wave-family
operation follow?" by a linear scan over `MIROp::MQop | MIROp::MWop`.  A `false` there is the
`in_place` bucket: 14 of the 105 eligible sites.  The handover hypothesises that some of those
14 are refused only because the scan cannot see an intervening *overwrite*.

This probe answers the sharper question for every one of the 14, from the compiled program:

    does the later wave operation READ the field the site wrote
    (so the resource is genuinely live and the refusal is correct),
    or does it DEFINE/OVERWRITE the field before any read
    (so the site's write is dead and the refusal is over-conservative)?

TWO LEGS, BECAUSE ONE LEG IS NOT EVIDENCE
-----------------------------------------
Leg 1 (static, from the emitted MIR) applies an explicit resource model: which MIR operations
write the shared wave register file psi, and which observe it.  Every entry of that model
carries the line of the reference simulator and of the RTL that establishes it.

Leg 2 (empirical) does not trust that model at all.  It compiles each program, executes it on
the **independent Python model** (qslc/tests/independent_sim/isa_sim.py, which the RTL
three-way crosscheck uses as its second implementation), and records psi before and after
every retired instruction.  The claim "this instruction does not touch psi" is then a
measurement on a second implementation, not a reading of the first one.

Output: T1_LIVENESS.json in this directory.

Usage:
    python qslc/tests/isa_gap_probe/t1_liveness.py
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
INDEP = ROOT / "qslc" / "tests" / "independent_sim"
sys.path.insert(0, str(PAPER))
sys.path.insert(0, str(INDEP))

import measure_isa_gap as M  # noqa: E402

EXE = ROOT / "target" / "release" / "qslc.exe"

# --------------------------------------------------------------------------- resource model
#
# psi is the machine's single 16-lane wave register file (`Registers::psi_re/psi_im`).  A wave
# operation is a read-modify-write of it.  The MIR opcode is NOT the answer to "does this touch
# psi", because `MIROp::MQop` covers both the wave-field transforms and the QOP family, and in
# this machine the QOP family executes as a general-purpose register operation.
#
# Evidence, per entry (reference simulator + authoritative RTL):
#   qq    0x00  sim.rs `QISOp::QQ`   : `gpr[rd] = gpr[rs1]`            -- no psi
#               qis_alu.v:19,198     : "QQ(4'h0)=gpr copy (CU psi 面移除 ... golden 无 psi 写)"
#   qft   0x04  sim.rs `QISOp::QFT`  : `gpr[rd] = gpr[rs1] * ((imm%8)+1)` -- no psi
#               qis_alu.v:81         : "QFT -- val*((imm%8)+1) wrapping"
#   qwt   0x08  sim.rs `QISOp::QWT`  : `gpr[rd] = gpr[rs1] * factor`    -- no psi
#   qent  0x0C  sim.rs `QISOp::QENT` : `gpr[rd] = gpr[rs1] * gpr[rs2]`  -- no psi
#   qfft  0x02  sim.rs `QISOp::QFFT | QISOp::QIFFT` : transforms psi_re/psi_im (line 1055+)
#   qifft 0x03  (same arm)
#   wconv 0x10  sim.rs `exec_wconv`  : reads psi into old_re/old_im, writes psi_re/psi_im
#               qis_alu.v:100-108    : whole-array engine over psi_re_in/psi_im_in
#   watt  0x14  sim.rs `exec_watt`   : `psi[k] *= hd`                   -- read-modify-write
#               qis_alu.v:119-120
#   wpool 0x18  sim.rs `exec_wpool`  : reads old psi, writes psi        -- read-modify-write
#               qis_alu.v:141-146
#   wnorm 0x1C  sim.rs `exec_wnorm`  : reads psi (norm), writes psi     -- read-modify-write
#               qis_alu.v:163-168
#   wsync       sim.rs `exec_wsync`  : increments `barrier_cnt` only    -- no psi
#               (and `wsync` has no opcode at all: qis_pkg.vh defines no OP_WSYNC, so the
#                MWop name-resolution arm drops it as a scaffold -> LIROp::NOP)
#
# The default for anything not listed is CONSERVATIVE: MQop/MWop families are assumed to touch
# psi unless the list above names them.  Being wrong in that direction only refuses more.

PSI_READING_GPR_ONLY_MQOP = {"qq", "qft", "qwt", "qent"}
PSI_WRITING_MQOP = {"qfft", "qifft"}
PSI_NONREADING_MWOP = {"wsync"}


def writes_psi(op: str, func: str) -> bool:
    if op == "MQop":
        return func not in PSI_READING_GPR_ONLY_MQOP
    if op == "MWop":
        return True
    return False


def reads_psi(op: str, func: str) -> bool:
    if op == "MQop":
        return func not in PSI_READING_GPR_ONLY_MQOP
    if op == "MWop":
        return func not in PSI_NONREADING_MWOP
    return False


# --------------------------------------------------------------------------- empirical leg
#
# A zero initial psi makes a psi-writing operation invisible (wconv of the zero field is the
# zero field), so a trace over the corpus as-shipped measures nothing.  The field is therefore
# seeded with four distinct non-trivial values and a per-opcode verdict is taken over all of
# them: an operation is recorded as psi-writing only if some seed makes it change psi.

def _seeds():
    ramp_re = [(l * 7 + 3) & 0xFFFF for l in range(16)]
    ramp_im = [(l * 11 + 5) & 0xFFFF for l in range(16)]
    alt_re = [0xFFFF if l % 2 else 1 for l in range(16)]
    alt_im = [1 if l % 2 else 0x7FFF for l in range(16)]
    rnd_re = [(1103515245 * (l + 1) + 12345) & 0xFFFF for l in range(16)]
    rnd_im = [(22695477 * (l + 1) + 1) & 0xFFFF for l in range(16)]
    return [ramp_re, ramp_im], [alt_re, alt_im], [rnd_re, rnd_im]


def trace_opcodes(binary: Path):
    """Per-opcode observable-effect table, measured on the independent Python model.

    Returns {opcode: {"psi_changed": bool, "gpr_changed": bool, "retired": int,
                      "addresses": [..]}} aggregated over the seeded runs.
    """
    import isa_sim
    import qis2

    img = qis2.load(str(binary))
    table: dict = {}
    for seed in _seeds():
        st = isa_sim.QISState()
        st.psi_re = list(seed[0])
        st.psi_im = list(seed[1])
        core = isa_sim.SequentialCore(img.instructions, st)
        for _ in range(20000):
            before = (list(core.st.psi_re), list(core.st.psi_im), list(core.st.gpr))
            ins = core.insts[core.st.pc] if core.st.pc < len(core.insts) else None
            if not core.step():
                break
            after = (list(core.st.psi_re), list(core.st.psi_im), list(core.st.gpr))
            key = "0x%02X" % (ins.opcode if ins else -1)
            e = table.setdefault(key, {"psi_changed": False, "gpr_changed": False,
                                       "retired": 0, "addresses": []})
            e["psi_changed"] = e["psi_changed"] or before[:2] != after[:2]
            e["gpr_changed"] = e["gpr_changed"] or before[2] != after[2]
            e["retired"] += 1
            if ins is not None and ins.addr not in e["addresses"]:
                e["addresses"].append(ins.addr)
    return table


# MIR wave-family (op, func) -> the machine opcode the compiler lowers it to, established from
# qis_pkg.vh / sim.rs decode and *checked* by the probe against the traces it observes.
FUNC_TO_OPCODE = {
    ("MQop", "qq"): "0x00", ("MQop", "qfft"): "0x02", ("MQop", "qifft"): "0x03",
    ("MQop", "qft"): "0x04", ("MQop", "qwt"): "0x08", ("MQop", "qent"): "0x0C",
    ("MWop", "wconv"): "0x10", ("MWop", "watt"): "0x14",
    ("MWop", "wpool"): "0x18", ("MWop", "wnorm"): "0x1C",
}


def main() -> int:
    doc = json.loads((PAPER / "ISA_GAP.json").read_text(encoding="utf-8"))
    tmp = Path(tempfile.mkdtemp(prefix="t1_live_"))
    rows = []
    ordinal = 0

    print("=" * 100)
    print("  T1: per-site liveness of the 14 `in_place` refusals")
    print("=" * 100)

    for p in doc["programs"]:
        if not p.get("in_place"):
            continue
        name, src = p["program"], p["source"]
        path = ROOT / src.replace("\\", "/")
        if not path.exists():
            hits = M.resolve(name)
            path = hits[0]

        mir_path = tmp / (name.replace(".", "_") + ".mir")
        rep, emitted, err, _cmd = M.run_bennett(path, mir_path, False)
        assert err is None, (name, err)
        original = M.strip_pass_artifacts(emitted)
        sites = M.classify_sites(original, False)

        # empirical leg: compile the same source and trace psi on the second implementation
        binary = tmp / (name.replace(".", "_") + ".qis2")
        cp = subprocess.run([str(EXE), "compile", str(path), "-o", str(binary)],
                            cwd=ROOT, capture_output=True, text=True,
                            encoding="utf-8", errors="replace")
        trace = trace_opcodes(binary) if cp.returncode == 0 and binary.exists() else None

        # cross-check the lowering table against what the program actually retired: every
        # MIR wave-family op in this program must have its opcode present, and every retired
        # QOP/WOP opcode must be one this program's MIR declares.
        mir_opcodes = sorted({FUNC_TO_OPCODE.get((x["op"], x["func"]))
                              for x in original if x["op"] in M.WAVE_FAMILY} - {None})
        seen_opcodes = sorted(k for k in (trace or {}) if k in FUNC_TO_OPCODE.values())
        assert set(mir_opcodes) == set(seen_opcodes), (
            name, "lowering table disagrees with the observed stream",
            mir_opcodes, seen_opcodes)

        for s in sites:
            if s["outcome"] != "in_place":
                continue
            ordinal += 1
            inst = original[s["index"]]
            site_writes = writes_psi(inst["op"], inst["func"])
            code = FUNC_TO_OPCODE.get((inst["op"], inst["func"]))
            emp_site = (trace or {}).get(code) if code else None
            later = [(j, x) for j, x in enumerate(original)
                     if j > s["index"] and x["op"] in M.WAVE_FAMILY]
            later_reads = [{"index": j, "op": x["op"], "func": x["func"],
                            "opcode": FUNC_TO_OPCODE.get((x["op"], x["func"])),
                            "reads_psi": reads_psi(x["op"], x["func"]),
                            "empirical_writes_psi": bool(
                                ((trace or {}).get(FUNC_TO_OPCODE.get((x["op"], x["func"])))
                                 or {}).get("psi_changed"))}
                           for j, x in later]
            any_later_read = any(x["reads_psi"] for x in later_reads)
            # The refusal only needs to hold if the site itself wrote the field.
            if not site_writes:
                verdict = "dead_write"
                layer = "3-observability"
                why = ("the site's forward operation writes no psi at all, so the "
                       "confinement test is asking about the wrong resource; the pass has "
                       "already established that its destination register is dead")
            elif any_later_read:
                verdict = "genuinely_live"
                layer = "correct"
                why = ("the site writes psi and a later operation reads psi, so the field "
                       "is genuinely live and the refusal is correct")
            else:
                verdict = "dead_write"
                layer = "3-observability"
                why = "the site writes psi but no later operation reads psi"
            emp = paired = None
            rows.append({
                "ordinal": ordinal, "program": name, "source": src,
                "mir_index": s["index"], "op": inst["op"], "func": inst["func"],
                "dest": inst["dest"], "src1": inst["src1"], "imm": inst["imm"],
                "machine_opcode": code,
                "site_writes_psi": site_writes,
                "empirical_site_writes_psi": bool((emp_site or {}).get("psi_changed")),
                "empirical_site_gpr_changed": bool((emp_site or {}).get("gpr_changed")),
                "empirical_site_retired": (emp_site or {}).get("retired"),
                "later_wave_ops": later_reads,
                "any_later_reads_psi": any_later_read,
                "verdict": verdict, "refusal_layer": layer, "why": why,
            })
            print()
            print("SITE #%-2d %-24s MIR idx=%-3d %s func=%s dest=%-5s src1=%-6s imm=%s"
                  % (ordinal, name, s["index"], inst["op"], inst["func"], inst["dest"],
                     inst["src1"] or "-", inst["imm"]))
            print("        site writes psi : model=%-5s  independent model (seeded, 3 runs):"
                  " psi_changed=%s  gpr_changed=%s  retired=%s"
                  % (site_writes, (emp_site or {}).get("psi_changed"),
                     (emp_site or {}).get("gpr_changed"), (emp_site or {}).get("retired")))
            print("        later wave ops  : %s" % (
                ", ".join("%s/%s(%s)@%d[reads_psi=%s,emp_writes_psi=%s]"
                          % (x["op"], x["func"], x["opcode"], x["index"], x["reads_psi"],
                             x["empirical_writes_psi"]) for x in later_reads) or "none"))
            print("        VERDICT         : %s  (%s)" % (verdict, layer))

    summary = {
        "sites": len(rows),
        "genuinely_live": sum(1 for r in rows if r["verdict"] == "genuinely_live"),
        "dead_write": sum(1 for r in rows if r["verdict"] == "dead_write"),
        "model_and_empirical_disagreements": [
            {"program": r["program"], "mir_index": r["mir_index"], "func": r["func"],
             "model_says_writes_psi": r["site_writes_psi"],
             "independent_model_says_writes_psi": r["empirical_site_writes_psi"]}
            for r in rows if r["site_writes_psi"] != r["empirical_site_writes_psi"]],
        "by_forward": {},
    }
    for r in rows:
        b = summary["by_forward"].setdefault(r["func"], {"n": 0, "genuinely_live": 0,
                                                         "dead_write": 0})
        b["n"] += 1
        b[r["verdict"]] += 1

    out = {
        "schema": "weave_summer.bennett.t1_liveness/v1",
        "question": ("For each of the 14 in_place sites: does the later wave operation READ "
                     "the field the site wrote (refusal correct), or DEFINE/OVERWRITE it "
                     "before any read (refusal over-conservative)?"),
        "resource_model": {
            "psi_reading_gpr_only_mqop": sorted(PSI_READING_GPR_ONLY_MQOP),
            "psi_writing_mqop": sorted(PSI_WRITING_MQOP),
            "psi_nonreading_mwop": sorted(PSI_NONREADING_MWOP),
            "default": "conservative: an unlisted MQop/MWop func is assumed to touch psi",
            "func_to_machine_opcode": {"%s/%s" % k: v
                                       for k, v in sorted(FUNC_TO_OPCODE.items())},
            "empirical_method": (
                "each program is compiled and executed on the independent Python model "
                "(qslc/tests/independent_sim/isa_sim.py, SequentialCore) three times with "
                "distinct non-trivial seeded psi fields; an operation is recorded as "
                "psi-writing iff some seed makes psi differ across it"),
        },
        "summary": summary,
        "sites": rows,
    }
    (HERE / "T1_LIVENESS.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print()
    print("-" * 100)
    print("T1 summary: %d sites -- genuinely_live=%d  dead_write=%d  (by forward: %s)"
          % (summary["sites"], summary["genuinely_live"], summary["dead_write"],
             json.dumps(summary["by_forward"])))
    print("model-vs-independent-model disagreements on 'writes psi': %d"
          % len(summary["model_and_empirical_disagreements"]))
    print("wrote", HERE / "T1_LIVENESS.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
