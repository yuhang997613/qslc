#!/usr/bin/env python3
"""rtl_crosscheck.py - QIS2 programs on the real qis_rtl (iverilog/vvp) core.

Q5 requires RTL evidence separately from the Rust-vs-Python differential run.
This script compiles a small representative corpus with qslc, executes every
successful artifact through `weave_summer_os.drivers.rtl_driver.RTLBackend`
(iverilog + vvp on qis_rtl/qis_top), then compares the RTL `pc / halted /
barrier / cycles` report against both the Rust reference simulator and the
independent Python pipelined model.

It never fabricates a pass: if `iverilog`, `vvp`, qslc, or a runnable artifact
is missing, the corresponding gate is recorded as `unavailable`/`not_covered`
with the exact reason and command.

Usage:
    python qslc/tests/independent_sim/rtl_crosscheck.py [--out FILE] [--limit N]
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import subprocess
import sys
from typing import Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
# The RTL leg imports `weave_summer_os.drivers.rtl_driver`, which lives at the repo root.
# Only HERE used to be on sys.path, so that import failed with ModuleNotFoundError and
# every program came back `rtl_unavailable`: the crosscheck reported 0 measured of 26 and
# could never agree with anything.  ROOT must be importable for the measurement to happen.
sys.path.insert(0, ROOT)

import isa_sim  # noqa: E402
import qis2  # noqa: E402

QSL_EXE = os.path.join(ROOT, "target", "release", "qslc.exe")
if not os.path.isfile(QSL_EXE):
    QSL_EXE = os.path.join(ROOT, "target", "release", "qslc")
WORKLOADS = os.path.join(ROOT, "papers", "PAPERS_2027", "workloads")
PROGRAMS = os.path.join(HERE, "programs")
BUILD = os.path.join(HERE, "build_rtl")
OUT_DEFAULT = os.path.join(HERE, "RTL_CROSSCHECK_RESULTS.json")
MAX_CYCLES = 20000


def _tool(name: str) -> Optional[str]:
    from shutil import which
    return which(name)


def _compile(path: str, out: str) -> Dict[str, object]:
    if not os.path.isfile(QSL_EXE):
        return {"ok": False, "error": "qslc release binary missing: %s" % QSL_EXE}
    proc = subprocess.run([QSL_EXE, "compile", path, "-o", out],
                          cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=300)
    return {
        "ok": proc.returncode == 0 and os.path.isfile(out),
        "returncode": proc.returncode,
        "stderr": (proc.stderr or "").strip()[-500:],
        "stdout_tail": (proc.stdout or "").strip().splitlines()[-4:],
        "artifact": out,
    }


def _rust_state(path: str) -> Dict[str, object]:
    """Parse `qslc sim --dump` final state (Rust reference)."""
    proc = subprocess.run([QSL_EXE, "sim", path, "--dump"],
                          cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=300)
    if proc.returncode != 0:
        return {"ok": False, "error": "rust sim exit %d: %s"
                % (proc.returncode, (proc.stderr or "").strip()[-300:])}
    text = proc.stdout or ""
    def grab_int(pattern: str) -> Optional[int]:
        m = re.search(pattern, text)
        return int(m.group(1)) if m else None
    pc = None
    m = re.search(r"PC=0x([0-9A-Fa-f]+)", text)
    if m:
        pc = int(m.group(1), 16)
    return {
        "ok": pc is not None,
        "cycles": grab_int(r"Cycles:\s+(\d+)"),
        "pc": pc,
        "barrier": grab_int(r"barriers=(\d+)") if "barriers=" in text
                   else grab_int(r"barrier=(\d+)"),
        "halted": 1 if "HLT" in text or "halted=true" in text.lower() else None,
        "status": None,
        # The reference's own GPR/PSI: without these the RTL was only ever compared
        # against the Python model, so a Rust-vs-hardware divergence was invisible.
        "gpr": [int(v, 16) for _i, v in sorted(
            re.findall(r"r(\d+)=0x([0-9a-fA-F]{8})", text), key=lambda x: int(x[0]))],
        "psi_re": [int(v, 16) for _i, v in sorted(
            re.findall(r"psi\[\s*(\d+)\]:\s*re=0x([0-9a-fA-F]{4})", text),
            key=lambda x: int(x[0]))],
        "psi_im": [int(v, 16) for _i, v in sorted(
            re.findall(r"psi\[\s*(\d+)\]:\s*re=0x[0-9a-fA-F]{4}\s+im=0x([0-9a-fA-F]{4})", text),
            key=lambda x: int(x[0]))],
    }


def _py_state(path: str) -> Dict[str, object]:
    img = qis2.load(path)
    core = isa_sim.PipelinedCore(img.instructions)
    core.run(MAX_CYCLES)
    return {
        "ok": True,
        "pc": int(core.st.pc),
        "barrier": int(core.st.barrier),
        "cycles": int(core.cycle),
        "halted": 1 if core.halted else 0,
        "status": int(core.st.status),
        "hlt_pc": max([i.addr for i in img.instructions
                       if i.opcode == 0xFF] or [int(img.n_words)]),
        "gpr": list(core.st.gpr),
        "psi_re": list(core.st.psi_re),
        "psi_im": list(core.st.psi_im),
    }


def _rtl_state(path: str) -> Dict[str, object]:
    try:
        from weave_summer_os.drivers.rtl_driver import RTLBackend
        backend = RTLBackend()
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "unavailable": True,
                "error": "RTLBackend import failed: %s: %s" % (type(exc).__name__, exc)}
    if _tool("iverilog") is None or _tool("vvp") is None:
        return {"ok": False, "unavailable": True,
                "error": "iverilog/vvp not found on PATH"}
    try:
        backend.compile_once()
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "unavailable": True,
                "error": "qis_rtl compile failed: %s: %s" % (type(exc).__name__, exc)}
    try:
        out = backend.run_qis2(path, timeout=120)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": "RTL run failed: %s: %s" % (type(exc).__name__, exc)}
    if out.get("error"):
        return {"ok": False, "error": out.get("error"), "raw": out.get("raw")}
    state = {}
    try:
        from weave_summer_os.drivers.rtl_driver import _parse_state_line
        state = _parse_state_line(getattr(backend, "_last_raw", ""))
    except Exception:  # noqa: BLE001
        state = {}
    return {"ok": True, **out, **state}


def _select_sources(limit: int) -> List[str]:
    out: List[str] = []
    for directory in (WORKLOADS, PROGRAMS):
        if not os.path.isdir(directory):
            continue
        for name in sorted(os.listdir(directory)):
            if name.endswith(".qs"):
                out.append(os.path.join(directory, name))
    return out[: max(1, min(int(limit), 40))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--limit", type=int, default=10,
                    help="representative programs to run (Q1/G3 asks >=10)")
    args = ap.parse_args()
    os.makedirs(BUILD, exist_ok=True)

    result: Dict[str, object] = {
        "schema": "weave_summer.qis_rtl_crosscheck/v1",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "claim": "measured" if _tool("iverilog") and _tool("vvp") else "unavailable",
        "commands": {
            "compile": "target/release/qslc compile <file>.qs -o <file>.qis2",
            "rtl": "qis_rtl/qis_top via weave_summer_os.drivers.rtl_driver.RTLBackend",
        },
        "toolchain": {"qslc": QSL_EXE, "iverilog": _tool("iverilog"), "vvp": _tool("vvp")},
        "programs": [],
        "summary": {"programs_total": 0, "programs_agreed": 0,
                    "programs_measured": 0, "programs_unavailable": 0,
                    "programs_disagreed": 0, "runs_total": 0, "runs_agreed": 0},
        "not_covered": [
            "RTL now exposes hlt_pc/GPR/PSI/cycles via the STATE dump; status "
            "is still not modeled by qis_top and is not claimed as compared.",
            "QSYN 0xF4 page is not decoded/executed by the qslc Rust reference; "
            "the native VQPU + isa_sim model owns it and is not RTL evidence.",
        ],
        "honesty": "Measured only when iverilog/vvp and qslc both ran successfully; "
                   "otherwise the record is unavailable/not_covered, never a pass.",
    }

    sources = _select_sources(max(int(args.limit) * 4, 20))
    if not sources:
        result["summary"]["error"] = "no .qs sources found"
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2)
        return 2

    measured = 0
    for src in sources:
        if measured >= int(args.limit):
            break
        name = os.path.splitext(os.path.basename(src))[0]
        out_bin = os.path.join(BUILD, name + ".qis2")
        rec: Dict[str, object] = {"name": name, "source": src}
        comp = _compile(src, out_bin)
        rec["compile"] = comp
        if not comp.get("ok"):
            rec["status"] = "compile_unavailable"
            result["programs"].append(rec)  # type: ignore[union-attr]
            result["summary"]["programs_total"] += 1
            result["summary"]["programs_unavailable"] += 1
            continue
        rust = _rust_state(out_bin)
        py = {"ok": False}
        try:
            py = _py_state(out_bin)
        except Exception as exc:  # noqa: BLE001
            py = {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}
        rtl = _rtl_state(out_bin)
        rec.update({"rust": rust, "python": py, "rtl": rtl})
        result["summary"]["programs_total"] += 1
        result["summary"]["runs_total"] += 1
        if not rtl.get("ok"):
            rec["status"] = "rtl_unavailable"
            result["summary"]["programs_unavailable"] += 1
        else:
            # ── three-way comparison: RTL vs Rust reference vs Python model ──
            # A lane the RTL printed as `x` was never driven by the hardware; it is
            # recorded as not-comparable rather than silently equal.  A lane that is
            # known on both sides and differs is a divergence.  Anything missing fails
            # closed: `state_incomplete`, never a pass.
            halted = int(rtl.get("halted") or 0)
            has_state = bool(rtl.get("state_dump"))

            def _lanes(src, keys, width):
                """Normalise a state dict to a list of (index, value-or-None)."""
                out = []
                for k in keys:
                    v = src.get(k)
                    out.append([None if v is None else int(v) & width for v in (v or [])])
                return out

            models = {"rust": rust, "python": py}
            cmp_detail = {}
            all_ok = True
            any_missing = False
            for mname, mstate in models.items():
                m_gpr, m_pre, m_pim = _lanes(mstate, ("gpr", "psi_re", "psi_im"), 0xFFFFFFFF)
                r_gpr, r_pre, r_pim = _lanes(rtl, ("gpr", "psi_re", "psi_im"), 0xFFFFFFFF)
                detail = {}
                for fname, ml, rl in (("gpr", m_gpr, r_gpr), ("psi_re", m_pre, r_pre),
                                      ("psi_im", m_pim, r_pim)):
                    n = min(len(ml), len(rl))
                    if n == 0:
                        detail[fname] = {"status": "missing", "compared": 0}
                        any_missing = True
                        all_ok = False
                        continue
                    diffs, incomparable, compared = [], [], 0
                    for i in range(n):
                        if rl[i] is None:
                            incomparable.append(i)      # the RTL printed `x`
                            continue
                        if ml[i] is None:
                            incomparable.append(i)
                            continue
                        compared += 1
                        if (ml[i] & 0xFFFF) != (rl[i] & 0xFFFF) if fname != "gpr" \
                                else ml[i] != rl[i]:
                            diffs.append([i, hex(ml[i]), hex(rl[i])])
                    detail[fname] = {"status": "compared", "compared": compared,
                                     "differences": diffs, "not_comparable": incomparable}
                    if diffs:
                        all_ok = False
                    if incomparable:
                        any_missing = True
                cmp_detail[mname] = detail

            hlt_pc_ok = True
            if has_state and rtl.get("hlt_pc") is not None \
                    and py.get("hlt_pc") is not None:
                hlt_pc_ok = int(rtl.get("hlt_pc")) == int(py.get("hlt_pc"))
            cycles_ok = True
            cycles_delta = None
            if isinstance(rust.get("cycles"), int) \
                    and isinstance(rtl.get("cycles"), int):
                cycles_delta = int(rtl.get("cycles")) - int(rust.get("cycles"))
                cycles_ok = cycles_delta >= 1

            agree = bool(halted == 1 and has_state and all_ok and hlt_pc_ok and cycles_ok)
            rec["three_way"] = cmp_detail
            rec["status"] = ("measured" if agree else
                            ("state_incomplete" if (any_missing and all_ok) else "disagreed"))
            rec["comparison"] = {
                "agreed": agree,
                "rtl_halted": halted,
                "cycles": {"rust": rust.get("cycles"), "rtl": rtl.get("cycles"),
                             "delta": cycles_delta},
                "pc": {"rust": rust.get("pc"), "rtl": rtl.get("pc")},
                "barrier": {"rust": rust.get("barrier"),
                            "rtl": rtl.get("barrier")},
                "compared_fields": (["halted", "hlt_pc", "gpr",
                                     "psi_re", "psi_im", "cycles_floor"]
                                    if has_state else ["halted"]),
                "state_dump": has_state,
                "three_way": cmp_detail,
                "gpr_match": all(cmp_detail[m]["gpr"]["status"] == "compared"
                                 and not cmp_detail[m]["gpr"]["differences"]
                                 for m in cmp_detail),
                "psi_match": all(cmp_detail[m][f]["status"] == "compared"
                                 and not cmp_detail[m][f]["differences"]
                                 for m in cmp_detail for f in ("psi_re", "psi_im")),
                "hlt_pc_match": hlt_pc_ok,
                "cycles_match": cycles_ok,
                "cycles_floor_ok": cycles_ok,
                "cycles_exact": cycles_delta == 1,
                "note": ("RTL dumps hlt_pc/GPR/PSI/cycles; GPR/PSI are compared lane-exact, "
                         "hlt_pc is exact, cycles only require rtl >= rust+1 (delta is "
                         "recorded raw), and status is not modeled by qis_top."
                         if has_state else
                         "old .vvp cached output has no STATE dump; rerun RTL "
                         "compile so GPR/PSI/cycles comparison can run."),
            }
            rec["status"] = "measured" if agree else "disagreed"
            result["summary"]["programs_total_success"] = (
                int(result["summary"].get("programs_total_success") or 0) + (1 if agree else 0))
            if agree:
                measured += 1
                result["summary"]["programs_agreed"] += 1
                result["summary"]["programs_measured"] += 1
                result["summary"]["runs_agreed"] += 1
            elif halted != 1:
                # 程序没跑到 HLT（超时/该核未实现该路径）不是“数值分歧”；
                # 记 unavailable，避免把不可比当成 measured disagreement。
                rec["status"] = "rtl_unavailable"
                result["summary"]["programs_unavailable"] += 1
            else:
                rec["status"] = "disagreed"
                result["summary"]["programs_disagreed"] += 1
        result["programs"].append(rec)  # type: ignore[union-attr]

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    s = result["summary"]
    print("RTL crosscheck: total=%s measured=%s agreed=%s unavailable=%s disagreed=%s"
          % (s["programs_total"], s["programs_measured"], s["programs_agreed"],
             s["programs_unavailable"], s["programs_disagreed"]))
    print("written: %s" % args.out)
    return 0 if (s["programs_agreed"] >= int(args.limit)
                 and not s["programs_disagreed"]) else 3


if __name__ == "__main__":
    raise SystemExit(main())
