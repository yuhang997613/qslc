#!/usr/bin/env python3
"""T5: the loop-aware liveness defect -- reproduction, rule, and re-measurement.

THE DEFECT
----------
`BennettPass::resource_is_dead_after` (qslc/src/mir.rs) used to answer "is the resource this
site wrote observed afterwards?" by scanning the instruction list *forward from the site*.
That scan has no back-edge awareness, so a site inside a loop whose resource is read at the
**top** of the same loop reads as dead: the use sits at a lower index, and the only way to
reach it is the back edge at the end.

`papers/Bennett_Compiler/REV_EXT_EXEC.json` is the state of record for the consequence.
On `test_loop_unroll.qs` the injected program preserves r0 and the barrier and restores the
field exactly, and yet

    "gpr_identical_shipped_vs_injected": false
    "gpr_differences_shipped_vs_injected": {"4": [1110, 0], "5": [1111, 0]}

That is not an "observable result" the framework gets to ignore: r5 is the loop's induction
variable.  The site is the `wvadd` at MIR index 9 (`%r7 := i + %k1`) inside the loop whose head
is MIR index 1 (`L1`) and whose back edge is the `MJmp -> L1` at index 10; `%r7` is read at
index 8 (`pass i, %r7`) on the *next* iteration.  The injected `OP_SUB` therefore ran on every
iteration and cancelled the increment.

WHAT THIS PROBE MEASURES
------------------------
Leg 0  reproduction, by executing: the **archived** build the extension produced before this
       pass (`_rev_ext/test_loop_unroll.inj.ext.qis2`, whose SHA-256 is recorded here) is run
       against the un-injected build of the same source, and the register difference is compared
       field by field with what REV_EXT_EXEC.json recorded.  The build the *current* compiler
       emits is run too, so the artifact shows both the defect and its removal.
Leg 1  the site and the loop, read off the emitted MIR: every site the loop-aware rule refuses
       and the linear rule admitted, with the loop interval that contains it and the reachable
       observation that decides it -- the witness instruction named.
Leg 2  the mechanism, on the **independent Python model** (qslc/tests/independent_sim): both
       builds are executed there with a per-instruction-index counter.  The model does not ship
       the two opt-in opcodes these builds contain, so this probe supplies them locally
       (decode entries + the semantics of `qslc/src/sim.rs`: `OP_SUB 0x93` at :1335,
       `OP_UNPOOL 0x19` at :1939) and then checks that the independent model's architectural
       state is *identical* to `qslc sim --isa rev-ext` at the same retired count -- for all 16
       GPRs and all 16 psi lanes.  The shared model is not modified.
Leg 3  re-measurement over the 18-program corpus: the rev-ext partition recomputed twice, with
       the linear rule and with the control-flow rule, listing every site whose verdict moved,
       and compared against the compiler's own JSON report for the same run.

Output: T5_LOOP_LIVENESS.json in this directory.

Usage:
    python papers/Bennett_Compiler/measure_isa_gap.py --isa rev-ext --out \
        papers/Bennett_Compiler/ISA_GAP_REV_EXT.json
    python qslc/tests/isa_gap_probe/t5_loop_liveness.py
"""
from __future__ import annotations

import hashlib
import json
import re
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
WORKLOAD = "test_loop_unroll.qs"
ARCHIVED_INJECTED = PAPER / "_rev_ext" / "test_loop_unroll.inj.ext.qis2"
GPR_ONLY_QOP = set(M.GPR_ONLY_QOP)
OP_SUB, OP_UNPOOL = 0x93, 0x19

# What REV_EXT_EXEC.json recorded for this workload *before* the loop-aware rule removed the
# site (`generated_at` 2026-10-05T14:55:16):
#     "gpr_identical_shipped_vs_injected": false
#     "gpr_differences_shipped_vs_injected": {"4": [1110, 0], "5": [1111, 0]}
# The artifact no longer carries that row, and that is the fix rather than a gap in the record:
# the site is refused now, so the workload is no longer one the pass injects into.  The numbers
# are pinned here, together with the digest of the build that produced them, so that the
# reproduction does not depend on an artifact that has since moved on.
RECORDED_PRE_CHANGE_DIFF = {"4": [1110, 0], "5": [1111, 0]}
RECORDED_PRE_CHANGE_BUILD_SHA256 = (
    "b3ccdd6a2c25b12d85c77e93bc742ce656edfe746f781585809f9d33c6bf1f2a")


# --------------------------------------------------------------------------- resource model
#
# The same two predicates the pass uses, restated here so this probe does not read the answer
# out of the implementation it is checking (measure_isa_gap.py carries the same pair as a
# transcription of mir.rs; T1_LIVENESS.json carries the evidence for every entry).

def writes_wave_field(op: str, func: str) -> bool:
    if op == "MQop":
        return func not in GPR_ONLY_QOP
    if op == "MWop":
        return True
    return False


def reads_wave_field(op: str, func: str) -> bool:
    if op == "MQop":
        return func not in GPR_ONLY_QOP
    if op == "MWop":
        return func != "wsync"
    return False


# --------------------------------------------------------------------------- the two rules

def linear_dead_ext(insts, idx, op, func, dest):
    """The rule as it stood before this pass: same resource model, "later" = later in the list."""
    if not writes_wave_field(op, func):
        return not M.used_after(insts, dest, idx)
    for later in insts[idx + 1:]:
        if reads_wave_field(later["op"], later["func"]):
            return False
        if later["op"] == "MRet" and later["src1"] and M.is_wave_name(later["src1"], insts):
            return False
    return True


def cfg_dead_ext(insts, idx, op, func, dest):
    """The loop-aware rule, as implemented in mir.rs::resource_is_dead_after (isa_rev_ext)."""
    return M.resource_is_dead_after(insts, idx, op, func, dest, True)


def observers(insts, idx, op, func, dest):
    """Every reachable instruction that observes the resource this site wrote, with its kind.

    A reachability of `None` means the jump targets could not be resolved, i.e. every
    instruction is treated as reachable -- the rule's conservative branch.
    """
    seen = M.reachable_after(insts, idx)
    field = writes_wave_field(op, func)
    out = []
    for j, x in enumerate(insts):
        if seen is not None and not seen[j]:
            continue
        if field:
            if reads_wave_field(x["op"], x["func"]):
                out.append({"index": j, "op": x["op"], "func": x["func"], "kind": "reads_psi"})
            elif x["op"] == "MRet" and x["src1"] and M.is_wave_name(x["src1"], insts):
                out.append({"index": j, "op": x["op"], "func": x["func"],
                            "kind": "returns_wave"})
        elif x["src1"] == dest or x["src2"] == dest:
            out.append({"index": j, "op": x["op"], "func": x["func"],
                        "kind": "reads_%s" % dest})
    return out


def loops_of(insts):
    """Every back edge [head, tail] of the MIR: a jump whose target index is at or below it."""
    labels = M.label_index(insts)
    loops = []
    for i, inst in enumerate(insts):
        if inst["op"] in ("MJmp", "MBranch") and inst["target"]:
            t = labels.get(inst["target"])
            if t is not None and t <= i:
                loops.append({"head": t, "tail": i, "target": inst["target"]})
    return loops


def enclosing_loop(insts, idx):
    """The innermost back-edge interval containing `idx`, or None."""
    best = None
    for lp in loops_of(insts):
        if lp["head"] <= idx <= lp["tail"]:
            if best is None or (lp["tail"] - lp["head"]) < (best["tail"] - best["head"]):
                best = lp
    return best


# --------------------------------------------------------------------------- execution legs

def ref_state(binary: Path, isa_rev_ext: bool):
    """`qslc sim <binary> --dump`, parsed: the reference simulator's architectural state."""
    cmd = [str(EXE), "sim", str(binary), "--dump"]
    if isa_rev_ext:
        cmd += ["--isa", "rev-ext"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    t = (r.stdout or "") + (r.stderr or "")
    gpr = {int(m.group(1)): int(m.group(2), 16)
           for m in re.finditer(r"r(\d+)=0x([0-9a-fA-F]{8})", t)}
    psi = {int(m.group(1)): (int(m.group(2), 16), int(m.group(3), 16))
           for m in re.finditer(
               r"psi\[\s*(\d+)\]:\s*re=0x([0-9a-fA-F]{4})\s+im=0x([0-9a-fA-F]{4})", t)}
    bar = re.search(r"barrier=(\d+)", t)
    ret = re.search(r"Retired:\s+(\d+)", t)
    if not gpr:
        return {"ok": False, "error": t.strip()[-400:]}
    return {"ok": True, "gpr": gpr, "psi": psi,
            "barrier": int(bar.group(1)) if bar else None,
            "retired": int(ret.group(1)) if ret else None}


def _shim():
    """Teach this process's view of the independent model the two opt-in opcodes, and count.

    The shared module is not written to: the decode entries and the two semantics functions
    live here, and whatever they produce is checked against `qslc sim` below.
    """
    import isa_sim
    import qis2

    qis2.OPCODE_TO_NAME.setdefault(OP_SUB, "sub")
    qis2.OPCODE_TO_FAMILY.setdefault(OP_SUB, "SCALAR")
    qis2.OPCODE_TO_NAME.setdefault(OP_UNPOOL, "unpool")
    qis2.OPCODE_TO_FAMILY.setdefault(OP_UNPOOL, "WOP")
    orig = isa_sim.execute_instruction

    def exec_ext(st, ins):
        if ins.opcode == OP_SUB:                      # sim.rs:1335
            st.gpr[ins.rd] = (st.gpr[ins.rs1] - st.gpr[ins.rs2]) & 0xFFFFFFFF
            st.status = 0xFF
            return False
        if ins.opcode == OP_UNPOOL:                   # sim.rs:1939
            ps = ins.imm if ins.imm > 0 else 2
            ps = 16 if ps > 16 else ps
            n_out = 16 // ps
            mask = st.gpr[ins.rs1]
            src_re, src_im = list(st.psi_re), list(st.psi_im)
            out_re, out_im = list(src_re), list(src_im)
            for k in range(n_out):
                argmax = min((mask >> (4 * k)) & 0xF, ps - 1)
                mean = src_im[k]
                for j in range(ps):
                    idx = k * ps + j
                    if idx < 16:
                        out_re[idx] = src_re[k] if j == argmax else 0
                        out_im[idx] = mean
            st.psi_re, st.psi_im = out_re, out_im
            st.status = 0xFF
            return False
        return orig(st, ins)

    return isa_sim, qis2, exec_ext, orig


def independent_state(binary: Path, stop_at_retired: int = None, max_cycles: int = 200000):
    """Run a build on the independent Python model, counting executions per instruction index.

    `test_loop_unroll.qs` contains an unbounded loop, so the two simulators do not stop at the
    same place by cycle budget (the reference is a 5-stage pipeline with stalls; this core
    retires one instruction per cycle).  `stop_at_retired` stops this core at the reference's
    retired count, at which point the two must agree architecturally -- which is checked, for
    all 16 GPRs and all 16 psi lanes, by the caller.
    """
    isa_sim, qis2, exec_ext, orig = _shim()
    isa_sim.execute_instruction = exec_ext
    try:
        img = qis2.load(str(binary))
        core = isa_sim.SequentialCore(img.instructions)
        counts = {}
        for _ in range(max_cycles):
            if core.st.pc >= len(core.insts):
                break
            if stop_at_retired is not None and core.retired >= stop_at_retired:
                break
            idx = core.st.pc
            if not core.step():
                break
            counts[idx] = counts.get(idx, 0) + 1
    finally:
        isa_sim.execute_instruction = orig
    return {"gpr": list(core.st.gpr),
            "psi": {k: (core.st.psi_re[k], core.st.psi_im[k]) for k in range(16)},
            "psi_re": list(core.st.psi_re), "psi_im": list(core.st.psi_im),
            "retired": core.retired, "cycle": core.cycle, "counts": counts,
            "disasm": [{"index": i, "addr": x.addr, "opcode": x.opcode,
                        "mnemonic": x.mnemonic, "rd": x.rd, "rs1": x.rs1,
                        "rs2": x.rs2, "imm": x.imm}
                       for i, x in enumerate(img.instructions)]}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- corpus sweep

def corpus_rows(tmp: Path):
    """The 18-program corpus, with the rev-ext partition recomputed under both rules."""
    items, _unresolved = M.corpus()
    rows = []
    for group, name, path in items:
        mir_path = tmp / (name.replace(".", "_") + ".mir")
        rep, emitted, err, _cmd = M.run_bennett(path, mir_path, True)
        if err is not None:
            rows.append({"program": name, "group": group, "status": "not_measured",
                         "error": err})
            continue
        original = M.strip_pass_artifacts(emitted)
        sites = []
        for idx, inst in enumerate(original):
            if not inst["dest"] or M.used_after(original, inst["dest"], idx):
                continue                      # not an eligible site (dest-last-use)
            rev = M.INVERSE_OF.get((inst["op"], inst["func"])) \
                or M.INVERSE_OF_OP_KEYED.get(inst["op"])
            dead_lin = linear_dead_ext(original, idx, inst["op"], inst["func"], inst["dest"])
            dead_cfg = cfg_dead_ext(original, idx, inst["op"], inst["func"], inst["dest"])
            enc = (M.inverse_lir_gated(inst["func"], rev[0], inst["imm"], inst["dest"],
                                       inst["src1"], True) if rev else None)
            moved = bool(dead_lin and not dead_cfg)
            sites.append({
                "index": idx, "op": inst["op"], "func": inst["func"],
                "dest": inst["dest"], "src1": inst["src1"], "imm": inst["imm"],
                "reverse_operator": rev[0] if rev else None, "encoding": enc,
                "dead_linear": dead_lin, "dead_cfg": dead_cfg,
                "refused_by_loop_awareness": moved,
                "loop": enclosing_loop(original, idx) if moved else None,
                "resource": ("psi" if writes_wave_field(inst["op"], inst["func"])
                             else inst["dest"]),
                "reachable_observers": (observers(original, idx, inst["op"], inst["func"],
                                                  inst["dest"]) if moved else []),
            })

        def bucket(key):
            """The four buckets `inject` fills, in its own order: a site with no reverse
            operator at all is `skipped`, not `unencodable` -- encodability is only asked of a
            site that has an inverse operator to encode (mir.rs `inject`)."""
            inj = unenc = inpl = skip = 0
            for s in sites:
                if s["reverse_operator"] is None:
                    skip += 1
                elif not s["dead_" + key]:
                    inpl += 1
                elif s["encoding"] is not None:
                    inj += 1
                else:
                    unenc += 1
            return {"injected": inj, "unencodable": unenc, "in_place": inpl, "skipped": skip}

        rust = {"injected": rep["injected"], "unencodable": rep["unencodable"],
                "in_place": rep["in_place"],
                "skipped": rep["eligible"] - rep["injected"] - rep["unencodable"]
                           - rep["in_place"]}
        rows.append({
            "program": name, "group": group, "source": M.rel(path), "status": "measured",
            "mir_instructions": rep["mir_instructions"], "eligible": rep["eligible"],
            "partition_linear": bucket("linear"),
            "partition_cfg": bucket("cfg"),
            "rust_partition": rust,
            "cfg_agrees_with_compiler": bucket("cfg") == rust,
            "sites": sites,
        })
    return rows


def main() -> int:
    if not EXE.exists():
        print("FATAL: %s not found; build the compiler first." % EXE, file=sys.stderr)
        return 2
    if not ARCHIVED_INJECTED.exists():
        print("FATAL: %s not found; it is the pre-change build this probe reproduces."
              % ARCHIVED_INJECTED, file=sys.stderr)
        return 2
    if not (PAPER / "ISA_GAP_REV_EXT.json").exists():
        print("FATAL: ISA_GAP_REV_EXT.json not found; run "
              "`measure_isa_gap.py --isa rev-ext --out ISA_GAP_REV_EXT.json` first.",
              file=sys.stderr)
        return 2

    tmp = Path(tempfile.mkdtemp(prefix="t5_loop_"))
    src = ROOT / "papers" / "PAPERS_2027" / "workloads" / WORKLOAD
    if not src.exists():
        src = M.resolve(WORKLOAD)[0]

    out: dict = {
        "schema": "weave_summer.bennett.t5_loop_liveness/v1",
        "question": ("Was a site admitted whose resource is observed on a later iteration "
                     "through a back edge, and what does making the admit filter loop-aware do "
                     "to the realised count?"),
        "rules": {
            "linear": ("the rule before this pass: the resource must not be read later in the "
                       "instruction list (MIROp::used_after / the scan in "
                       "resource_is_dead_after)"),
            "control_flow": ("the rule now: the resource must not be read on any path from the "
                             "site, back edges included (BennettPass::reachable_after).  Plain "
                             "reachability, not a kill-aware dataflow: it can call a site live "
                             "that a kill-aware analysis would call dead, so its error is "
                             "always towards refusal, never towards injection"),
        },
    }

    # ---------------------------------------------------------------- leg 0: reproduce
    a_bin = tmp / "test_loop_unroll.A.qis2"
    c_now = tmp / "test_loop_unroll.C_now.qis2"
    mir_now = tmp / "test_loop_unroll.C_now.mir"
    subprocess.run([str(EXE), "compile", str(src), "-o", str(a_bin)],
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
    ben = subprocess.run([str(EXE), "bennett", str(src), "--threshold", "0.0", "--metric",
                          "rs", "--isa", "rev-ext", "--json", "--emit-mir", str(mir_now),
                          "--emit-qis2", str(c_now)],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    report = None
    for line in reversed((ben.stdout or "").splitlines()):
        if line.strip().startswith("{"):
            report = json.loads(line.strip())
            break
    A = ref_state(a_bin, False)
    C_old = ref_state(ARCHIVED_INJECTED, True)
    C_new = ref_state(c_now, True)
    recorded = json.loads((PAPER / "REV_EXT_EXEC.json").read_text(encoding="utf-8"))
    recorded_row = next((p for p in recorded["programs"]
                         if p["program"] == WORKLOAD and p.get("status") == "measured"), None)

    def gpr_diff(x, y):
        return {str(k): [x.get(k), y.get(k)] for k in sorted(set(x) | set(y))
                if x.get(k) != y.get(k)}

    old_diff = gpr_diff(A["gpr"], C_old["gpr"])
    new_diff = gpr_diff(A["gpr"], C_new["gpr"])
    out["reproduction"] = {
        "program": WORKLOAD,
        "source": M.rel(src),
        "recorded_by": ("papers/Bennett_Compiler/REV_EXT_EXEC.json, "
                        "generated_at 2026-10-05T14:55:16, field "
                        "programs[test_loop_unroll.qs].gpr_differences_shipped_vs_injected"),
        "recorded_field_present_in_the_current_artifact": bool(recorded_row),
        "recorded_value": RECORDED_PRE_CHANGE_DIFF,
        "recorded_build_sha256": RECORDED_PRE_CHANGE_BUILD_SHA256,
        "pre_change_build": M.rel(ARCHIVED_INJECTED),
        "pre_change_build_sha256": sha256(ARCHIVED_INJECTED),
        "pre_change_build_is_the_one_that_produced_the_record":
            sha256(ARCHIVED_INJECTED) == RECORDED_PRE_CHANGE_BUILD_SHA256,
        "shipped_build_sha256": sha256(a_bin),
        "measured_difference_pre_change_build": old_diff,
        "measured_difference_current_build": new_diff,
        "measured_matches_the_record": old_diff == RECORDED_PRE_CHANGE_DIFF,
        "A_shipped": {"gpr": A["gpr"], "barrier": A["barrier"], "retired": A["retired"]},
        "C_pre_change": {"gpr": C_old["gpr"], "barrier": C_old["barrier"],
                         "retired": C_old["retired"]},
        "C_current": {"gpr": C_new["gpr"], "barrier": C_new["barrier"],
                      "retired": C_new["retired"]},
        "psi_identical_pre_change": A["psi"] == C_old["psi"],
        "why_the_absolute_values_are_not_the_criterion": (
            "the source is `loop { ... }` with no exit, so both builds stop where the "
            "simulator's cycle budget stops them, and the two builds fit a different number of "
            "iterations into the same budget (the injected build carries four extra clock "
            "markers per iteration).  The cap-independent statements are the loop invariant "
            "`r5 == r4 + 1` and `r5 == the number of iterations executed`, which leg 2 counts "
            "on the independent model"),
        "note": ("r0 and the barrier agree in both builds, which is why the framework's notion "
                 "of an observable result did not catch this; the register file does not, and "
                 "r5 is the loop's induction variable"),
    }

    # ---------------------------------------------------------------- leg 1: the site
    emitted = M.parse_mir(mir_now)
    original = M.strip_pass_artifacts(emitted)
    site_rows = []
    for idx, inst in enumerate(original):
        if not inst["dest"] or M.used_after(original, inst["dest"], idx):
            continue
        dead_lin = linear_dead_ext(original, idx, inst["op"], inst["func"], inst["dest"])
        dead_cfg = cfg_dead_ext(original, idx, inst["op"], inst["func"], inst["dest"])
        if dead_lin == dead_cfg:
            continue
        reach = M.reachable_after(original, idx)
        site_rows.append({
            "mir_index": idx, "op": inst["op"], "func": inst["func"], "dest": inst["dest"],
            "src1": inst["src1"], "src2": inst["src2"], "imm": inst["imm"],
            "label": inst["label"], "target": inst["target"],
            "resource": ("psi (the shared 16-lane wave register file)"
                         if writes_wave_field(inst["op"], inst["func"])
                         else "the private register %s" % inst["dest"]),
            "dead_under_linear_rule": dead_lin, "dead_under_cfg_rule": dead_cfg,
            "loop": enclosing_loop(original, idx),
            "site_is_inside_its_own_reachable_set": (
                True if reach is None else bool(reach[idx])),
            "reachable_observers": observers(original, idx, inst["op"], inst["func"],
                                             inst["dest"]),
        })
    out["site"] = {
        "program": WORKLOAD,
        "mir": [{"index": i, "op": x["op"], "func": x["func"], "dest": x["dest"],
                 "src1": x["src1"], "src2": x["src2"], "imm": x["imm"],
                 "label": x["label"], "target": x["target"]}
                for i, x in enumerate(original)],
        "back_edges": loops_of(original),
        "sites_refused_by_the_loop_aware_rule": site_rows,
        "compiler_report_under_rev_ext_now": report,
    }

    # ---------------------------------------------------------------- leg 2: the mechanism
    ind_a = independent_state(a_bin, stop_at_retired=A["retired"])
    ind_old = independent_state(ARCHIVED_INJECTED, stop_at_retired=C_old["retired"])
    ind_new = independent_state(c_now, stop_at_retired=C_new["retired"])

    def add_index(state):
        """The index of the loop's `add r5, r4, r3` (0x94): one execution per iteration."""
        return next((d["index"] for d in state["disasm"] if d["opcode"] == 0x94), None)

    def guard_invariant(state):
        """`r5` is the loop's induction variable.  Cap-independent statement, per build:

        * `iterations`  = how many times the loop's `add` executed (counted, not inferred);
        * `r5`          = what the guard register ended at;
        * the invariant the injected `OP_SUB` broke is `r5 == iterations`, with `r4 = r5 - 1`
          (the loop is `r4 := r5; r5 := r4 + 1`).
        """
        i = add_index(state)
        iterations = state["counts"].get(i) if i is not None else None
        r5 = state["gpr"][5]
        if iterations is None:
            return {"iterations": None, "r5": r5, "holds": None}
        return {"add_index": i, "iterations": iterations, "r4": state["gpr"][4], "r5": r5,
                "r5_minus_r4": r5 - state["gpr"][4],
                "guard_counts_the_iterations": r5 == iterations,
                "holds": r5 == iterations and r5 - state["gpr"][4] == 1}

    sub_index = next((d["index"] for d in ind_old["disasm"] if d["opcode"] == OP_SUB), None)
    unpool_index = next((d["index"] for d in ind_old["disasm"] if d["opcode"] == OP_UNPOOL),
                        None)
    inv_a, inv_old, inv_new = (guard_invariant(ind_a), guard_invariant(ind_old),
                               guard_invariant(ind_new))
    out["mechanism_on_the_independent_model"] = {
        "method": ("qslc/tests/independent_sim/isa_sim.py SequentialCore, run with a "
                   "per-instruction-index execution counter and stopped at the reference "
                   "simulator's retired count, so the two builds are compared at the same "
                   "architectural point.  The two opt-in opcodes the pre-change build contains "
                   "are supplied by this probe (decode entries + the semantics of sim.rs:1335 "
                   "for OP_SUB 0x93 and sim.rs:1939 for OP_UNPOOL 0x19); the shared model is "
                   "not modified"),
        "A_shipped": {"retired": ind_a["retired"], "gpr": [hex(v) for v in ind_a["gpr"]],
                      "execution_counts_by_index": {str(k): v for k, v in
                                                    sorted(ind_a["counts"].items())},
                      "loop": inv_a},
        "C_pre_change": {
            "retired": ind_old["retired"], "gpr": [hex(v) for v in ind_old["gpr"]],
            "execution_counts_by_index": {str(k): v for k, v in
                                          sorted(ind_old["counts"].items())},
            "loop": inv_old,
            "injected_sub_index": sub_index,
            "injected_sub_executions": (ind_old["counts"].get(sub_index)
                                        if sub_index is not None else None),
            "injected_unpool_index": unpool_index,
            "injected_unpool_executions": (ind_old["counts"].get(unpool_index)
                                           if unpool_index is not None else None),
            "disasm": ind_old["disasm"],
        },
        "C_current": {"retired": ind_new["retired"],
                      "gpr": [hex(v) for v in ind_new["gpr"]],
                      "execution_counts_by_index": {str(k): v for k, v in
                                                    sorted(ind_new["counts"].items())},
                      "loop": inv_new},
        "the_injected_sub_ran_once_per_iteration": (
            sub_index is not None and inv_old["iterations"] is not None
            and ind_old["counts"].get(sub_index) == inv_old["iterations"]),
        "the_guard_broke_and_is_restored": (
            bool(inv_a["holds"]) and not bool(inv_old["holds"]) and bool(inv_new["holds"])),
        "independent_agrees_with_reference_on_A": (
            [ind_a["gpr"][k] for k in range(16)] == [A["gpr"].get(k) for k in range(16)]
            and ind_a["psi"] == A["psi"]),
        "independent_agrees_with_reference_on_C_pre_change": (
            [ind_old["gpr"][k] for k in range(16)] == [C_old["gpr"].get(k) for k in range(16)]
            and ind_old["psi"] == C_old["psi"]),
        "independent_agrees_with_reference_on_C_current": (
            [ind_new["gpr"][k] for k in range(16)] == [C_new["gpr"].get(k) for k in range(16)]
            and ind_new["psi"] == C_new["psi"]),
    }

    # ---------------------------------------------------------------- leg 3: re-measure
    rows = corpus_rows(tmp)
    measured = [r for r in rows if r["status"] == "measured"]
    moved = [{"program": r["program"], "source": r["source"],
              "partition_linear": r["partition_linear"],
              "partition_cfg": r["partition_cfg"],
              "sites_refused_by_the_loop_aware_rule": [
                  {"mir_index": s["index"], "op": s["op"], "func": s["func"],
                   "dest": s["dest"], "src1": s["src1"], "imm": s["imm"],
                   "resource": s["resource"], "loop": s["loop"],
                   "reachable_observers": s["reachable_observers"]}
                  for s in r["sites"] if s["refused_by_loop_awareness"]]}
             for r in measured if r["partition_linear"] != r["partition_cfg"]]
    ext = json.loads((PAPER / "ISA_GAP_REV_EXT.json").read_text(encoding="utf-8"))
    totals_cfg = {k: sum(r["partition_cfg"][k] for r in measured)
                  for k in ("injected", "unencodable", "in_place", "skipped")}
    totals_lin = {k: sum(r["partition_linear"][k] for r in measured)
                  for k in ("injected", "unencodable", "in_place", "skipped")}
    out["remeasurement"] = {
        "pinned_artifact": "papers/Bennett_Compiler/ISA_GAP_REV_EXT.json",
        "field": "summary.injected_total / summary.programs_with_injection",
        "programs": rows,
        "programs_whose_partition_moved": moved,
        "totals_under_the_linear_rule": totals_lin,
        "totals_under_the_control_flow_rule": totals_cfg,
        "programs_realising_under_the_control_flow_rule": [
            r["program"] for r in measured if r["partition_cfg"]["injected"]],
        "sites_realised_under_the_control_flow_rule": totals_cfg["injected"],
        "artifact_says": {
            "injected_total": ext["summary"]["injected_total"],
            "in_place_total": ext["summary"]["in_place_total"],
            "unencodable_total": ext["summary"]["unencodable_total"],
            "eligible_total": ext["summary"]["eligible_total"],
            "skipped_total": ext["summary"]["skipped_total"],
            "programs_with_injection": ext["summary"]["programs_with_injection"],
        },
        "every_program_agrees_with_the_compiler": all(
            r["cfg_agrees_with_compiler"] for r in measured),
        "artifact_partition_matches_this_recomputation": (
            totals_cfg["injected"] == ext["summary"]["injected_total"]
            and totals_cfg["unencodable"] == ext["summary"]["unencodable_total"]
            and totals_cfg["in_place"] == ext["summary"]["in_place_total"]),
    }

    (HERE / "T5_LOOP_LIVENESS.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    # ------------------------------------------------------------------ human report
    print("=" * 100)
    print("  T5: the loop-aware liveness defect and what fixing it does")
    print("=" * 100)
    r = out["reproduction"]
    print("leg 0  %s" % WORKLOAD)
    print("       recorded  %s = %s" % (r["recorded_by"].split(", ")[-1],
                                        json.dumps(r["recorded_value"])))
    print("       pre-change build %s  sha256=%s  (the build that produced the record: %s)"
          % (r["pre_change_build"], r["pre_change_build_sha256"][:32],
             r["pre_change_build_is_the_one_that_produced_the_record"]))
    print("       measured  %s   (agrees with the record: %s)"
          % (json.dumps(r["measured_difference_pre_change_build"]),
             r["measured_matches_the_record"]))
    print("       current build %s" % json.dumps(r["measured_difference_current_build"]))
    print("       r0 %s -> %s/%s, barrier %s -> %s/%s, field identical: %s"
          % (r["A_shipped"]["gpr"][0], r["C_pre_change"]["gpr"][0], r["C_current"]["gpr"][0],
             r["A_shipped"]["barrier"], r["C_pre_change"]["barrier"],
             r["C_current"]["barrier"], r["psi_identical_pre_change"]))
    print()
    print("leg 1  the site and the loop (MIR indices)")
    for lp in out["site"]["back_edges"]:
        print("       back edge: %s -> idx %d, taken from idx %d"
              % (lp["target"], lp["head"], lp["tail"]))
    for s in out["site"]["sites_refused_by_the_loop_aware_rule"]:
        print("       idx %-3d %-8s %-6s dest=%-5s src1=%-5s  resource=%s"
              % (s["mir_index"], s["op"], s["func"], s["dest"], s["src1"] or "-",
                 s["resource"]))
        print("              loop=%s  inside its own reachable set=%s"
              % (json.dumps(s["loop"]), s["site_is_inside_its_own_reachable_set"]))
        for o in s["reachable_observers"]:
            print("              observed by idx %-3d %-6s %-6s (%s)"
                  % (o["index"], o["op"], o["func"] or "-", o["kind"]))
    print()
    m = out["mechanism_on_the_independent_model"]
    print("leg 2  independent model, per-index execution counts")
    for tag, key in (("A        ", "A_shipped"), ("C(pre)   ", "C_pre_change"),
                     ("C(now)   ", "C_current")):
        lp = m[key]["loop"]
        print("       %s retired=%-6s iterations counted=%-6s r4=%-6s r5=%-6s "
              "r5 == iterations: %s"
              % (tag, m[key]["retired"], lp["iterations"],
                 lp.get("r4"), lp.get("r5"), lp.get("guard_counts_the_iterations")))
    print("       the injected 0x93 at index %s executed %s x == the iteration count: %s"
          % (m["C_pre_change"]["injected_sub_index"],
             m["C_pre_change"]["injected_sub_executions"],
             m["the_injected_sub_ran_once_per_iteration"]))
    print("       the guard broke in the pre-change build and is restored now: %s"
          % m["the_guard_broke_and_is_restored"])
    print("       independent model == `qslc sim` on all 16 GPRs and 16 psi lanes:  A=%s "
          "C_pre=%s C_now=%s"
          % (m["independent_agrees_with_reference_on_A"],
             m["independent_agrees_with_reference_on_C_pre_change"],
             m["independent_agrees_with_reference_on_C_current"]))
    print()
    print("leg 3  re-measurement over the corpus")
    for row in moved:
        print("       %-24s %s -> %s" % (row["program"], json.dumps(row["partition_linear"]),
                                        json.dumps(row["partition_cfg"])))
        for s in row["sites_refused_by_the_loop_aware_rule"]:
            print("              now refused: idx %-3d %-8s %-6s dest=%-5s resource=%-8s "
                  "loop=%s" % (s["mir_index"], s["op"], s["func"], s["dest"], s["resource"],
                               json.dumps(s["loop"])))
    rm = out["remeasurement"]
    print()
    print("       realised: linear rule %d site(s) over %d program(s) -> control-flow rule "
          "%d site(s) over %d program(s)"
          % (rm["totals_under_the_linear_rule"]["injected"],
             len([r for r in measured if r["partition_linear"]["injected"]]),
             rm["totals_under_the_control_flow_rule"]["injected"],
             len(rm["programs_realising_under_the_control_flow_rule"])))
    print("       in_place: %d -> %d     every program agrees with the compiler: %s"
          % (rm["totals_under_the_linear_rule"]["in_place"],
             rm["totals_under_the_control_flow_rule"]["in_place"],
             rm["every_program_agrees_with_the_compiler"]))
    print("       artifact says injected_total=%d in_place_total=%d programs_with_injection=%d"
          % (rm["artifact_says"]["injected_total"], rm["artifact_says"]["in_place_total"],
             rm["artifact_says"]["programs_with_injection"]))
    print()
    print("wrote", HERE / "T5_LOOP_LIVENESS.json")

    ok = (r["measured_matches_the_record"]
          and r["pre_change_build_is_the_one_that_produced_the_record"]
          and m["the_injected_sub_ran_once_per_iteration"]
          and m["the_guard_broke_and_is_restored"]
          and m["independent_agrees_with_reference_on_A"]
          and m["independent_agrees_with_reference_on_C_pre_change"]
          and m["independent_agrees_with_reference_on_C_current"]
          and rm["every_program_agrees_with_the_compiler"]
          and rm["artifact_partition_matches_this_recomputation"])
    print("VERDICT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
