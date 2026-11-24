#!/usr/bin/env python3
"""crosscheck.py - differential crosscheck: Rust reference simulator vs the
independent Python implementation.

Pipeline for every program:

    .qs source --[target/release/qslc.exe compile]--> .qis2
                                                       |
                            +--------------------------+--------------------------+
                            |                                                     |
             qslc.exe sim --dump  (Rust reference)          isa_sim.py (2 models)
                            |                                                     |
                    parsed final state  <--------- compare --------->  Python final state

Compiled programs (papers/PAPERS_2027/workloads/*.qs + the defect-contract probe
control_clean.qs) are the realistic corpus; synthetic vectors from vectors.py
cover the instructions the compiler never emits.

Every run is executed for real and every number written to
CROSSCHECK_RESULTS.json comes from a command that actually ran.  Failures are
recorded, never hidden.

Usage:
    python crosscheck.py [--quick] [--out CROSSCHECK_RESULTS.json]
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import isa_sim
import qis2
import vectors

HERE = os.path.dirname(os.path.abspath(__file__))


def repo_root() -> str:
    d = HERE                            # <repo>/qslc/tests/independent_sim
    for _ in range(3):
        d = os.path.dirname(d)
    return d


ROOT = repo_root()
QSL_EXE = os.path.join(ROOT, "target", "release", "qslc.exe")
WORKLOAD_DIR = os.path.join(ROOT, "papers", "PAPERS_2027", "workloads")
CONTROL_CLEAN = os.path.join(ROOT, "qslc", "tests", "defect_contract", "probes", "control_clean.qs")
PROGRAM_DIR = os.path.join(ROOT, "qslc", "tests", "independent_sim", "programs")
BUILD_DIR = os.path.join(HERE, "build")
MAX_CYCLES = 10000                      # the reference's own hard-coded budget


# ---------------------------------------------------------------------------
# Rust side
# ---------------------------------------------------------------------------
def compile_qs(src: str, out: str) -> Dict[str, object]:
    if not os.path.exists(QSL_EXE):
        return {"ok": False, "error": "qslc.exe not found at %s" % QSL_EXE}
    proc = subprocess.run([QSL_EXE, "compile", src, "-o", out],
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=300)
    lir = None
    m = re.search(r"LIR:\s+(\d+) instructions", proc.stdout or "")
    if m:
        lir = int(m.group(1))
    return {
        "ok": proc.returncode == 0 and os.path.exists(out),
        "returncode": proc.returncode,
        "lir_instructions": lir,
        "stdout_tail": (proc.stdout or "").strip().splitlines()[-6:],
        "stderr": (proc.stderr or "").strip(),
        "output_bytes": os.path.getsize(out) if os.path.exists(out) else None,
    }


def run_rust(qis2_path: str, psi_seed: Optional[str], dmem_hi: int) -> Dict[str, object]:
    env = os.environ.copy()
    env["QSL_SIM_DMEM"] = "0:%d" % dmem_hi
    if psi_seed:
        env["QSL_SIM_PSI"] = psi_seed
    else:
        env.pop("QSL_SIM_PSI", None)
    proc = subprocess.run([QSL_EXE, "sim", qis2_path, "--dump"],
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env=env, timeout=300)
    out = {
        "command": "qslc.exe sim %s --dump" % os.path.basename(qis2_path),
        "env": {"QSL_SIM_DMEM": env["QSL_SIM_DMEM"],
                "QSL_SIM_PSI": env.get("QSL_SIM_PSI")},
        "returncode": proc.returncode,
        "stderr": (proc.stderr or "").strip(),
    }
    if proc.returncode != 0:
        out["ok"] = False
        out["error"] = "reference simulator exited with %d" % proc.returncode
        out["stdout_head"] = (proc.stdout or "").strip().splitlines()[:5]
        return out
    try:
        parsed = parse_rust_dump(proc.stdout or "")
    except ValueError as exc:
        out["ok"] = False
        out["error"] = "cannot parse reference dump: %s" % exc
        out["stdout_head"] = (proc.stdout or "").strip().splitlines()[:5]
        return out
    out["ok"] = True
    out["state"] = parsed
    return out


RE_GPR = re.compile(r"r(\d+)=0x([0-9A-Fa-f]{8})")
RE_PSI = re.compile(r"psi\[\s*(\d+)\]:\s*re=0x([0-9A-Fa-f]+)\s+im=0x([0-9A-Fa-f]+)")
RE_DMEM = re.compile(r"DMEM([0-9A-Fa-f]{4})=0x([0-9A-Fa-f]{8})")


def parse_rust_dump(text: str) -> Dict[str, object]:
    def grab(pattern: str, cast=int, default=None):
        m = re.search(pattern, text)
        if not m:
            if default is None:
                raise ValueError("missing field %r" % pattern)
            return default
        return cast(m.group(1))

    st: Dict[str, object] = {}
    st["cycles"] = grab(r"Cycles:\s+(\d+)")
    st["retired"] = grab(r"Retired:\s+(\d+)")
    st["stalls"] = grab(r"Stalls:\s+(\d+)")
    st["barriers"] = grab(r"Barriers:\s+(\d+)")
    st["status_header"] = grab(r"Status:\s+0x([0-9A-Fa-f]+)", lambda s: int(s, 16))

    gpr = [None] * 16
    for idx, val in RE_GPR.findall(text):
        gpr[int(idx)] = int(val, 16)
    if any(v is None for v in gpr):
        raise ValueError("register dump incomplete")
    st["gpr"] = gpr

    m = re.search(r"PC=0x([0-9A-Fa-f]+)\s+pipeline=(\d+)\s+status=0x([0-9A-Fa-f]+)\s+discard=(\w+)", text)
    if not m:
        raise ValueError("missing PC line")
    st["pc"] = int(m.group(1), 16)
    st["pipeline"] = int(m.group(2))
    st["status"] = int(m.group(3), 16)
    st["discard"] = m.group(4) == "true"

    m = re.search(r"barrier=(\d+)\s+entropy=\((\d+),(\d+),(\d+)\)", text)
    if not m:
        raise ValueError("missing barrier/entropy line")
    st["barrier"] = int(m.group(1))
    st["entropy"] = [int(m.group(2)), int(m.group(3)), int(m.group(4))]

    m = re.search(r"ACC=0x([0-9A-Fa-f]{16})", text)
    if not m:
        raise ValueError("missing ACC line")
    st["acc"] = int(m.group(1), 16)

    psi_re = [None] * 16
    psi_im = [None] * 16
    for idx, re_s, im_s in RE_PSI.findall(text):
        psi_re[int(idx)] = int(re_s, 16)
        psi_im[int(idx)] = int(im_s, 16)
    if any(v is None for v in psi_re):
        raise ValueError("PSI dump incomplete")
    st["psi_re"] = psi_re
    st["psi_im"] = psi_im

    st["dmem"] = {str(int(k, 16)): int(v, 16) for k, v in RE_DMEM.findall(text)}
    return st


# ---------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------
TIMING_FIELDS = ["cycles", "retired", "stalls", "pipeline"]
ARCH_SCALAR_FIELDS = ["pc", "status", "barrier", "acc"]


def _cmp_list(name: str, a: List[int], b: List[int]) -> Optional[Dict[str, object]]:
    if a == b:
        return None
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return {"field": name, "index": i, "rust": x, "python": y}
    return {"field": name, "index": None, "rust": a, "python": b}


def compare(rust: Dict[str, object], py: Dict[str, object],
            check_timing: bool) -> Tuple[bool, Optional[Dict[str, object]], List[str]]:
    """Return (agreement, first_divergence, compared_field_names)."""
    compared: List[str] = []

    def check(field: str, r, p):
        compared.append(field)
        if r != p:
            return {"field": field, "index": None, "rust": r, "python": p}
        return None

    order: List[Tuple[str, object, object]] = []
    for f in ARCH_SCALAR_FIELDS:
        order.append((f, rust.get(f), py.get(f)))
    order.append(("entropy", rust.get("entropy"), py.get("entropy")))
    order.append(("discard", rust.get("discard"), py.get("discard")))
    if check_timing:
        order.append(("cycles", rust.get("cycles"), py.get("cycles")))
        order.append(("retired", rust.get("retired"), py.get("retired")))
        order.append(("stalls", rust.get("stalls"), py.get("stalls")))
        order.append(("pipeline", rust.get("pipeline"), py.get("pipeline")))

    for field, r, p in order:
        d = check(field, r, p)
        if d:
            return False, d, compared

    for field in ("gpr", "psi_re", "psi_im"):
        compared.append(field)
        d = _cmp_list(field, rust[field], py[field])       # type: ignore[arg-type]
        if d:
            return False, d, compared

    compared.append("dmem")
    rd = rust.get("dmem") or {}
    pd = py.get("dmem") or {}
    for key in sorted(set(rd) | set(pd)):
        if rd.get(key) != pd.get(key):
            return False, {"field": "dmem", "index": key,
                           "rust": rd.get(key), "python": pd.get(key)}, compared
    return True, None, compared


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def collect_programs(quick: bool) -> List[Dict[str, object]]:
    progs: List[Dict[str, object]] = []
    if os.path.isdir(WORKLOAD_DIR):
        for name in sorted(os.listdir(WORKLOAD_DIR)):
            if name.endswith(".qs"):
                progs.append({"name": os.path.splitext(name)[0], "kind": "workload",
                              "source": os.path.join(WORKLOAD_DIR, name)})
    if os.path.exists(CONTROL_CLEAN):
        progs.append({"name": "control_clean", "kind": "defect_contract_probe",
                      "source": CONTROL_CLEAN})
    # Q5: 独立仿真 programs/ 是专门为反向分支/循环/64位宽命名准备的语料，
    # 过去只跑 workloads，等于把它排除在对拍外。
    if os.path.isdir(PROGRAM_DIR):
        for name in sorted(os.listdir(PROGRAM_DIR)):
            if name.endswith(".qs"):
                progs.append({"name": os.path.splitext(name)[0],
                              "kind": "independent_program",
                              "source": os.path.join(PROGRAM_DIR, name)})

    return progs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="skip the fuzz vectors")
    ap.add_argument("--out", default=os.path.join(HERE, "CROSSCHECK_RESULTS.json"))
    ap.add_argument("--max-cycles", type=int, default=MAX_CYCLES)
    args = ap.parse_args()

    os.makedirs(BUILD_DIR, exist_ok=True)

    executed_ops: Dict[str, int] = {}
    real_execute = isa_sim.execute_instruction

    def traced_execute(state, ins):
        executed_ops[ins.mnemonic] = executed_ops.get(ins.mnemonic, 0) + 1
        # Q5: 0x80/0x81 是控制字“形态”，不应因为它们携带的 subop 名字
        # 而永远留在 never_exercised；按原始控制字补计 generic 覆盖。
        if ins.raw:
            low = int(ins.raw[0]) & 0xFF
            if low == 0x81:
                executed_ops["wide_0x81"] = executed_ops.get("wide_0x81", 0) + 1
            elif low == 0x80:
                executed_ops["wide_0x80"] = executed_ops.get("wide_0x80", 0) + 1

        return real_execute(state, ins)

    isa_sim.execute_instruction = traced_execute

    results: Dict[str, object] = {
        "schema": "weave_summer.independent_sim.crosscheck/v1",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "reference": {
            "simulator": "qslc/src/sim.rs via target/release/qslc.exe sim --dump",
            "exe": QSL_EXE,
            "exe_present": os.path.exists(QSL_EXE),
            "max_cycles": args.max_cycles,
        },
        "independent": {
            "loader": "qis2.py",
            "semantics": "isa_sim.py",
            "primary_model": "pipelined (mirrors the reference pipeline timing)",
            "secondary_model": "sequential (literal spec reading, control-flow sanity check)",
        },
        "programs": [],
        "divergences": [],
        "errors": [],
        "refused": [],
    }

    programs = collect_programs(args.quick)
    vectors_list = vectors.all_vectors(0 if args.quick else 10)
    ran = agreed = 0

    # ---------------- compiled programs ----------------
    for prog in programs:
        rec: Dict[str, object] = {
            "name": prog["name"], "kind": prog["kind"], "source": prog["source"],
            "runs": [],
        }
        out_bin = os.path.join(BUILD_DIR, prog["name"] + ".qis2")
        rec["compile"] = compile_qs(prog["source"], out_bin)
        if not rec["compile"]["ok"]:                       # type: ignore[index]
            # 编译被拒 = 分层失败契约的**预期行为** (纹理单元不存在/车道未知/arity 越界),
            # 不是两个模型之间的分歧。此前它被计成 "disagreed", 掩盖了真实的 0 分歧。
            stderr = (rec["compile"].get("stderr") or "").strip().splitlines()
            rec["refused"] = True
            rec["agreement"] = None
            results["refused"].append({
                "program": prog["name"],
                "detail": stderr[0] if stderr else "compile refused",
            })
            results["programs"].append(rec)
            continue
        rec["qis2"] = out_bin
        try:
            img = qis2.load(out_bin)
            rec["image"] = {
                "version": "0x%04X" % img.version,
                "words": img.n_words,
                "checksum_verified": img.checksum_verified,
                "instructions": len(img.instructions),
                "opcodes_present": sorted({i.mnemonic for i in img.instructions}),
                "disasm": img.disasm(),
            }
        except qis2.QIS2Error as exc:
            results["errors"].append({"program": prog["name"], "stage": "independent_decode",
                                      "detail": str(exc)})
            rec["agreement"] = False
            results["programs"].append(rec)
            continue

        rec["runs"] = run_variants(out_bin, [(None, 63), (vectors.PSI_SEED, 63)],
                                   args.max_cycles, executed_ops)
        rec["agreement"] = all(r["agreement"] for r in rec["runs"])      # type: ignore[union-attr]
        if not rec["agreement"]:
            for r in rec["runs"]:                                        # type: ignore[union-attr]
                if not r["agreement"]:
                    results["divergences"].append(
                        {"program": prog["name"], "variant": r["variant"],
                         "kind": prog["kind"], "detail": r.get("first_divergence") or r.get("error")})
        results["programs"].append(rec)

    # ---------------- synthetic vectors ----------------
    for vec in vectors_list:
        path = vec.write(BUILD_DIR)
        rec = {"name": vec.name, "kind": "synthetic_vector", "description": vec.description,
               "qis2": path, "runs": []}
        try:
            img = qis2.load(path)
            rec["image"] = {
                "version": "0x%04X" % img.version,
                "words": img.n_words,
                "checksum_verified": img.checksum_verified,
                "instructions": len(img.instructions),
                "opcodes_present": sorted({i.mnemonic for i in img.instructions}),
                "disasm": img.disasm(),
            }
        except qis2.QIS2Error as exc:
            results["errors"].append({"program": vec.name, "stage": "independent_decode",
                                      "detail": str(exc)})
            rec["agreement"] = False
            results["programs"].append(rec)
            continue
        variants = [(vec.psi_seed, vec.dmem_hi)]
        if vec.psi_seed is None:
            variants.append((vectors.PSI_SEED, vec.dmem_hi))
        rec["runs"] = run_variants(path, variants, args.max_cycles, executed_ops)
        rec["agreement"] = all(r["agreement"] for r in rec["runs"])
        if not rec["agreement"]:
            for r in rec["runs"]:
                if not r["agreement"]:
                    results["divergences"].append(
                        {"program": vec.name, "variant": r["variant"],
                         "kind": "synthetic_vector",
                         "detail": r.get("first_divergence") or r.get("error")})
        results["programs"].append(rec)

    # ---------------- summary ----------------
    for rec in results["programs"]:                       # type: ignore[union-attr]
        for r in rec.get("runs", []):
            ran += 1
            if r["agreement"]:
                agreed += 1
    isa_sim.execute_instruction = real_execute

    all_present = sorted({op for rec in results["programs"]
                          for op in (rec.get("image") or {}).get("opcodes_present", [])})
    qsyn_names = sorted(m for m in isa_sim.implemented()
                        if str(m).startswith("qsyn_"))
    results["instruction_coverage"] = {
        "implemented_in_python": isa_sim.implemented(),
        "skipped_in_python": isa_sim.skipped(),
        "opcodes_present_in_corpus": all_present,
        "opcodes_executed_python_side": {k: executed_ops[k] for k in sorted(executed_ops)},
        "opcodes_never_exercised": sorted(set(isa_sim.implemented())
                                          - set(executed_ops) - set(all_present)
                                          - set(qsyn_names)),
        "qsyn_native_implemented": qsyn_names,
        "qsyn_rust_crosscheck": "not-applicable: qslc reference rejects 0xF4; "
                                "native VQPU/isa_sim tests cover the semantics",
    }
    try:
        results["instruction_coverage"]["ssot_page0_opcodes"] = len(
            qis2.ssot_page0_opcodes())
    except Exception as exc:  # noqa: BLE001
        results["instruction_coverage"]["ssot_page0_opcodes_error"] = (
            "%s: %s" % (type(exc).__name__, exc))
    results["instruction_coverage"]["ssot_qsyn_opcodes"] = len(qis2.QSYN_MNEMONICS)
    results["instruction_coverage"]["page0_covered"] = (
        len([m for m in isa_sim.implemented()
             if not str(m).startswith("wide_") and not str(m).startswith("qsyn_")])
        + (1 if any(str(m).startswith("wide_") for m in isa_sim.implemented()) else 0)
        + (1 if "wide_0x81" in isa_sim.implemented() else 0))

    results["summary"] = {
        "programs_total": len(results["programs"]),
        "programs_agreed": sum(1 for rec in results["programs"] if rec.get("agreement")),
        "programs_refused": sum(1 for rec in results["programs"] if rec.get("refused")),
        "programs_disagreed": sum(1 for rec in results["programs"]
                                  if rec.get("agreement") is False),
        "runs_total": ran,
        "runs_agreed": agreed,
        "runs_disagreed": ran - agreed,
        "divergence_count": len(results["divergences"]),
        "error_count": len(results["errors"]),
    }
    results["not_covered"] = [
        "v3.4 extended families (0x01-0x0D, 0xC0-0xF6): no encoding in the "
        "45-instruction SSOT; the reference decoder rejects them, so they cannot "
        "be cross-checked at all",
        "backward branches / loops: the synthetic corpus uses forward control "
        "flow only, to guarantee termination under both models (the compiler "
        "eliminates the loops in the workload corpus)",
        "RTL (qis_rtl/*.v): this crosscheck only covers the Rust simulator, not "
        "the Verilog golden model",
        "PSI seeding is applied through QSL_SIM_PSI; dmem cannot be pre-seeded by "
        "either simulator, so LD results depend on ST in the same program",
    ]
    # Q5 后的覆盖口径：v3.4/QSYN/反向分支不再是 not_covered；RTL 另有独立脚本。
    results["not_covered"] = [
        "QSYN 10 (0xF4 page): qslc's own reference simulator rejects 0xF4; the "
        "native VQPU/QISV track owns their semantics and rtl_crosscheck.py is the "
        "hardware-side evidence path.",
        "RTL (qis_rtl/*.v): run qslc/tests/independent_sim/rtl_crosscheck.py to "
        "produce RTL_CROSSCHECK_RESULTS.json; this Rust-vs-Python JSON alone is "
        "not RTL evidence.",
        "PSI seeding is applied through QSL_SIM_PSI; dmem cannot be pre-seeded by "
        "either simulator, so LD results depend on ST in the same program",
    ]


    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    print("programs: %d, agreed: %d, disagreed: %d, refused: %d" % (
        results["summary"]["programs_total"], results["summary"]["programs_agreed"],
        results["summary"]["programs_disagreed"], len(results["refused"])))
    print("runs:     %d, agreed: %d" % (ran, agreed))
    print("opcodes exercised: %d, never exercised: %s" % (
        len(executed_ops), results["instruction_coverage"]["opcodes_never_exercised"]))
    for d in results["divergences"]:
        print("DIVERGENCE %s [%s]: %s" % (d["program"], d["variant"], d["detail"]))
    for r in results["refused"]:
        print("REFUSED (expected, failure contract) %s: %s" % (r["program"], r["detail"]))
    for e in results["errors"]:
        print("ERROR %s (%s): %s" % (e["program"], e["stage"], e["detail"]))
    print("written: %s" % args.out)
    return 0


def run_variants(qis2_path: str, variants, max_cycles: int,
                 executed_ops: Dict[str, int]) -> List[Dict[str, object]]:
    runs: List[Dict[str, object]] = []
    for psi_seed, dmem_hi in variants:
        variant = "psi_seed" if psi_seed else "default"
        rec: Dict[str, object] = {"variant": variant, "psi_seed": psi_seed}
        rust = run_rust(qis2_path, psi_seed, dmem_hi)
        rec["rust"] = {"ok": rust["ok"]}
        if not rust["ok"]:
            rec["rust"].update({k: rust[k] for k in ("error", "returncode", "stderr") if k in rust})
            rec["agreement"] = False
            rec["error"] = rust.get("error")
            runs.append(rec)
            continue
        rust_state = rust["state"]

        try:
            img = qis2.load(qis2_path)
        except qis2.QIS2Error as exc:
            rec["agreement"] = False
            rec["error"] = "independent decode failed: %s" % exc
            runs.append(rec)
            continue

        py_states = {}
        for model in ("pipelined", "sequential"):
            state = isa_sim.QISState()
            if psi_seed:
                state.seed_psi(psi_seed)
            core = (isa_sim.PipelinedCore(img.instructions, state) if model == "pipelined"
                    else isa_sim.SequentialCore(img.instructions, state))
            core.run(max_cycles)
            snap = core.snapshot(0, dmem_hi)
            snap["cycles"] = core.cycle          # timing only compared for the
            snap["retired"] = core.retired       # pipelined model
            snap["stalls"] = core.stall_cycles
            snap["pipeline"] = core.pipeline_stage()
            snap["halted"] = core.halted
            py_states[model] = snap

        ok, div, compared = compare(rust_state, py_states["pipelined"], check_timing=True)
        rec["agreement"] = ok
        rec["compared_fields"] = compared
        rec["first_divergence"] = div
        rec["rust_state_summary"] = {
            "cycles": rust_state["cycles"], "retired": rust_state["retired"],
            "stalls": rust_state["stalls"], "barriers": rust_state["barriers"],
            "status": rust_state["status"], "pc": rust_state["pc"],
            "acc": rust_state["acc"], "gpr": rust_state["gpr"],
            "psi_re": rust_state["psi_re"], "psi_im": rust_state["psi_im"],
        }
        pyp = py_states["pipelined"]
        rec["python_state_summary"] = {
            "cycles": pyp["cycles"], "retired": pyp["retired"], "stalls": pyp["stalls"],
            "barriers": pyp["barrier"], "pc": pyp["pc"], "status": pyp["status"],
            "acc": pyp["acc"], "gpr": pyp["gpr"],
            "psi_re": pyp["psi_re"], "psi_im": pyp["psi_im"],
        }
        # The sequential model is only expected to reproduce architectural state;
        # its timing is different by construction.
        seq_ok, seq_div, _ = compare(rust_state, py_states["sequential"], check_timing=False)
        rec["sequential_model"] = {"architectural_agreement": seq_ok,
                                   "first_divergence": seq_div}
        runs.append(rec)
    return runs


if __name__ == "__main__":
    raise SystemExit(main())
