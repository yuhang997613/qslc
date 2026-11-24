#!/usr/bin/env python3
"""classify_stream_change.py - 逐条**证明**语料基线的差异属于哪一处缺陷修复.

背景: baseline_hashes.json 是用"契约引入前的编译器"录制的。此后每一处缺陷修复都会
重写指令流, 因此 run_contract.py 报出的差异必须逐条裁决 (adjudicated.json)。
本脚本不做"数字对不上就改数字"的事: 它对每个变化的程序重新编译, 解码产物, 然后检查
该程序里**实际出现了哪些"修复前不可能出现"的构造**, 据此给出 defect 标签与理由。

判定规则 (每条都由当前代码的机制决定, 不是猜测):
  * C34/C35/C37  产物里出现条件分支 BEQ/BNE 或跳转 JMP
                 (修复前 MBranch/MJmp 被当作脚手架丢弃 => 全流无分支)
  * C36          产物里出现 LONG_LI 宽形态 (opcode 0x80, subop 7)
                 (修复前 MLi 被丢弃 => 常量从不进入产物)
  * C31/C37      产物里出现 PASS(rd=0) 而该程序有返回值
                 (修复前 MRet 被丢弃 => 返回值从不落进 r0)
  * C41          需要人工看 (字面量操作数物化) —— 默认并入 C36 组

用法:
    python classify_stream_change.py [--exe PATH] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

sys.path.insert(0, str(ROOT / "qslc" / "tests" / "independent_sim"))
try:
    from qis2 import load as qis2_load          # noqa: E402
except Exception as exc:                        # pragma: no cover
    print("cannot import qis2 decoder: %s" % exc, file=sys.stderr)
    raise SystemExit(2)

BRANCH_OPS = {0x60, 0x64, 0x68, 0x6C}
# 常量物化序列 (C36): 零种子 TTC rd,#0 紧跟 MSP rd, rd, #imm。
# 2026-10-02 修订: 早先用 LONG_LI (0x80/subop 7), 但 RTL 的解码器把它判为非法
# (qis_rtl/qis_decoder.v:538 的 default 臂), 于是改用四个实现都有的两条既有编码。
SEED_TTC = 0x30
CONST_MSP = 0x20
LEGACY_LLI_SUBOP = 7


def compile_one(exe: Path, src: Path, out: Path, debug_mir: bool = False):
    if out.exists():
        out.unlink()
    env = dict(**__import__("os").environ)
    if debug_mir:
        env["QSL_DEBUG_MIR_FULL"] = "1"
    r = subprocess.run([str(exe), "compile", str(src), "-o", str(out)],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=300, env=env)
    return r.returncode, out, (r.stderr or "")


_MIR_RE = None


def mir_evidence(stderr: str) -> dict:
    """从 MIR 转储里数出"修复前会被 LIR 无条件丢弃"的指令。

    这是**因果证据**: `git show :qslc/src/lir.rs` 的索引版本里
        MIROp::MLi | MIROp::MJmp | MIROp::MBranch | MIROp::MRet => return Ok(None)
    是无条件的。所以:
      * 活跃的 MLi (目标名被别的指令读过) => 修复前该常量从不进产物  -> C36
      * MRet                            => 修复前返回值从不落 r0      -> C31/C37
      * MJmp/MBranch                    => 修复前全流无分支            -> C34/C35/C37
    比"看产物里有没有某个构造"更稳: 它不依赖修复后选了哪种编码。
    """
    global _MIR_RE
    if _MIR_RE is None:
        import re as _re
        _MIR_RE = _re.compile(r"^MIR\s+\d+ \| (\w+)(@\S+)?(->\S+)? \| dest='([^']*)' "
                              r"src1='([^']*)' src2='([^']*)'", _re.M)
    rows = _MIR_RE.findall(stderr)
    read = set()
    for _op, _lbl, _tgt, _d, s1, s2 in rows:
        if s1:
            read.add(s1)
        if s2:
            read.add(s2)
    live_mli = sum(1 for op, _l, _t, d, _s1, _s2 in rows if op == "MLi" and d and d in read)
    mret = sum(1 for op, _l, _t, _d, _s1, _s2 in rows if op == "MRet")
    branch = sum(1 for op, _l, _t, _d, _s1, _s2 in rows if op in ("MJmp", "MBranch"))
    return {"mir_live_mli": live_mli, "mir_mret": mret, "mir_branch": branch,
            "mir_instructions": len(rows)}


def classify(img) -> dict:
    seq = [(i.opcode, i.rd, i.rs1, i.rs2, i.imm) for i in img.instructions]
    ops = [s[0] for s in seq]
    const_seqs = 0
    for k in range(len(seq) - 1):
        op, rd, _rs1, _rs2, imm = seq[k]
        nop, nrd, nrs1, _nrs2, _nimm = seq[k + 1]
        if op == SEED_TTC and imm == 0 and nop == CONST_MSP and nrd == rd and nrs1 == rd:
            const_seqs += 1
    n_legacy = sum(1 for i in img.instructions
                   if getattr(i, "wide_subop", None) == LEGACY_LLI_SUBOP)
    n_pass_r0 = sum(1 for s in seq if s[0] == 0x90 and s[1] == 0)
    return {
        "n_instructions": len(img.instructions),
        "has_branch": any(o in BRANCH_OPS for o in ops),
        "branch_ops": sorted({hex(o) for o in ops if o in BRANCH_OPS}),
        "n_const_materialisation": const_seqs,
        "n_legacy_long_li": n_legacy,
        "n_pass_rd0": n_pass_r0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=str(ROOT / "target" / "release" / "qslc.exe"))
    ap.add_argument("--json", default=str(HERE / "STREAM_CHANGE_CLASSIFICATION.json"))
    ap.add_argument("--files", nargs="*", default=None,
                    help="restrict to these repo-relative paths (default: the run_contract corpus_failures list)")
    args = ap.parse_args()

    exe = Path(args.exe)
    if not exe.exists():
        print("missing compiler: %s" % exe, file=sys.stderr)
        return 2

    if args.files:
        files = list(args.files)
    else:
        ev = json.load(open(HERE / "DEFECT_CONTRACT_EVIDENCE.json", encoding="utf-8"))
        files = [r["file"] for r in (ev.get("corpus_failures") or [])]

    tmp = Path(tempfile.mkdtemp(prefix="classify_"))
    rows = []
    for rel in files:
        src = ROOT / rel
        out = tmp / "o.qis2"
        code, _, stderr = compile_one(exe, src, out, debug_mir=True)
        row = {"file": rel, "compile_exit": code}
        if code != 0 or not out.exists():
            row["defect"] = "none"
            row["reason"] = "not accepted by the compiler (no stream to classify)"
            rows.append(row)
            continue
        try:
            info = classify(qis2_load(str(out)))
        except Exception as exc:
            row["defect"] = "none"
            row["reason"] = "decode error: %s" % str(exc)[:120]
            rows.append(row)
            continue
        row.update(info)
        mir = mir_evidence(stderr)
        row.update(mir)
        # 因果裁决: 以 MIR 里"修复前必被丢弃"的指令为准 (不依赖修复后选了哪种编码)
        tags = []
        if mir["mir_branch"] > 0:
            tags.append("C34/C35/C37")
        if mir["mir_live_mli"] > 0:
            tags.append("C36")
        if mir["mir_mret"] > 0:
            tags.append("C31/C37")
        if not tags:
            if info["has_branch"]:
                tags.append("C34/C35/C37")
            elif info["n_const_materialisation"] > 0:
                tags.append("C36")
            elif info["n_pass_rd0"] > 0:
                tags.append("C31/C37")
        row["defect"] = "+".join(dict.fromkeys(tags)) if tags else "baseline"
        bits = []
        if mir["mir_branch"]:
            bits.append("%d MJmp/MBranch in MIR (pre-fix: dropped as scaffold, no branch emitted)"
                        % mir["mir_branch"])
        if mir["mir_live_mli"]:
            bits.append("%d live MLi in MIR (pre-fix: dropped, so the constant never reached a register)"
                        % mir["mir_live_mli"])
        if mir["mir_mret"]:
            bits.append("%d MRet in MIR (pre-fix: dropped, so the return value never reached r0)"
                        % mir["mir_mret"])
        if info["n_const_materialisation"]:
            bits.append("%d constant(s) materialised as TTC zero seed + MSP"
                        % info["n_const_materialisation"])
        if info["n_legacy_long_li"]:
            bits.append("%d legacy LONG_LI left (RTL declares subop 7 illegal)"
                        % info["n_legacy_long_li"])
        if info["has_branch"]:
            bits.append("branches present in the stream (%s)" % ",".join(info["branch_ops"]))
        if info["n_pass_rd0"]:
            bits.append("%d PASS(rd=0) return path(s)" % info["n_pass_rd0"])
        row["reason"] = ("; ".join(bits)) if bits else \
            "no defect-shaped construct found; recorded as a plain baseline re-record"
        rows.append(row)

    by = {}
    for r in rows:
        by.setdefault(r["defect"], []).append(r["file"])
    doc = {"classified_with": str(exe), "files": len(rows),
           "by_defect": {k: len(v) for k, v in sorted(by.items())}, "rows": rows}
    json.dump(doc, open(args.json, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps({"files": doc["files"], "by_defect": doc["by_defect"]}, indent=1))
    for r in rows:
        print("  %-14s %s  (%s)" % (r["defect"], r["file"], r["reason"]))
    print("written: %s" % args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
