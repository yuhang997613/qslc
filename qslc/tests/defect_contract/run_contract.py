#!/usr/bin/env python3
"""run_contract.py - QSL 分层失败契约的完整验收 (三层).

A. 编译层探针: 曾经被静默接受的全部输入, 现在必须给出带行列号的诊断且退出码 1。
B. 二进制完整性: 校验和 / 未知操作码 / 截断, 以及写盘失败, 必须硬失败。
C. 语义中立性: 逐程序与"契约引入前的原始编译器"基线对照 —— 退出码一致,
   且被接受程序的指令流 (QIS2 头部之后的 4*n_words 字节) 逐字节一致。
输出 DEFECT_CONTRACT_EVIDENCE.json (verdict 字段为总判定)。
"""
import hashlib, json, subprocess, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXE = ROOT / "target" / "release" / "qslc.exe"

COMPILE_PROBES = {
    # 越界口径来自实测。F10 (2026-10-07): qenergy 的合法区间由通配的 1..3 收紧为
    # 按执行单元读口的 1..1 (见 qslc/src/hir.rs builtin_arity_base), 于是 4 个参数的
    # 诊断从 "expected 1..3, got 4" 变为 "expected 1, got 4"。
    # 断言文案必须是**真实诊断**, 不能是碰巧出现在成功日志里的 note。
    "qext_arity_violation.qs": (1, ["wrong number of arguments for 'qenergy'",
                                    "expected 1, got 4"]),
    "control_clean.qs": (0, []),
    # 跨域纪律 (新增能力): 组合两个不同物理域的值必须显式转换
    "domain_mix_rejected.qs": (1, ["cross-domain combination"]),
    "stray_chars.qs": (1, ["unexpected character '#'", "unexpected character '$'",
                           "unexpected character '?'", "unknown attribute '@'"]),
    "unknown_attr.qs": (1, ["unknown attribute '@foo'"]),
    "bare_attr.qs": (1, ["unknown attribute '@'"]),
    "unterminated_string.qs": (1, ["unterminated string literal"]),
    "unterminated_comment.qs": (1, ["unterminated block comment"]),
    "arity_zero.qs": (1, ["wrong number of arguments for 'wconv'"]),
    "arity_extra.qs": (1, ["wrong number of arguments for 'wconv'"]),
    "arity_4arg_wcb.qs": (1, ["expected 3, got 4"]),
    "arity_wrong_band.qs": (1, ["expected 2, got 1"]),
    "bad_builtin_attr.qs": (1, ["malformed @builtin(...) semantic"]),
    "non_ident_call.qs": (1, ["call target must be an identifier"]),
    "branch_two_operands.qs": (1, ["is a branch mnemonic"]),
    # 编码缺口: 默认必须"可见" (警告 + 成功摘要 + 真实源码行), 而不是静默降级为 NOP
    # 字面量车道现在会被真正物化 (TTC(0) 零种子 + MSP), 因此这个程序不再有缺口
    "encoding_gap.qs": (0, ["[OK] Compilation successful"]),
    # 新增: 已实现的降级与确实无硬件的拒绝
    "lanes_register.qs": (0, ["[OK] Compilation successful"]),
    "literal_lanes.qs": (0, ["[OK] Compilation successful"]),
    "fixed_and_sat.qs": (0, ["[OK] Compilation successful"]),
    "value_flow.qs": (0, ["[OK] Compilation successful"]),
    # 原 capability_tex/capability_geo 现在**能编译**了: 图形阶段已按既有编码组合实现
    "capability_tex.qs": (0, ["[OK] Compilation successful"]),
    "capability_geo.qs": (0, ["[OK] Compilation successful"]),
    "graphics_pipeline.qs": (0, ["[OK] Compilation successful"]),
}

def sha16(b):
    return hashlib.sha256(b).hexdigest()[:16].upper() if b is not None else "none"

def run(args):
    r = subprocess.run([str(EXE)] + args, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=300)
    return r.returncode, (r.stdout or "") + (r.stderr or "")

def stream_of(p):
    if not p.exists():
        return None
    d = p.read_bytes()
    if len(d) < 18 or d[:4] != b"QIS2":
        return None
    n = int.from_bytes(d[6:10], "little")
    return d[18:18 + 4 * n]

tmp = Path(tempfile.mkdtemp(prefix="qslc_contract_"))

# ---- A. compile probes ----
probe_rows, probe_fail = [], []
for name, (want, needles) in COMPILE_PROBES.items():
    out = tmp / (name + ".qis2")
    if out.exists():
        out.unlink()
    code, log = run(["compile", str(HERE / "probes" / name), "-o", str(out)])
    missing = [n for n in needles if n not in log]
    ok = (code == want) and not missing
    probe_rows.append({"probe": name, "want_exit": want, "exit": code,
                       "missing": missing, "pass": ok})
    if not ok:
        probe_fail.append(name)

# ---- B. binary integrity + emit failure ----
valid = tmp / "valid.qis2"
run(["compile", str(HERE / "probes" / "control_clean.qs"), "-o", str(valid)])
data = bytearray(valid.read_bytes())
corrupt = bytearray(data); corrupt[18] = 0x0E   # 0x03 现在是 v3.4 QIFFT (qis_pkg.vh), 改用 ISA 未定义的码位
flip = bytearray(data); flip[19] ^= 0x01
(tmp / "corrupt_opcode.qis2").write_bytes(corrupt)
(tmp / "truncated.qis2").write_bytes(data[:-4])
(tmp / "bitflip.qis2").write_bytes(flip)
sim_rows, sim_fail = [], []
for name, path, want_exit, needle in (
        ("valid", valid, 0, None),
        ("corrupt_opcode", tmp / "corrupt_opcode.qis2", 1, "unknown opcode"),
        ("truncated", tmp / "truncated.qis2", 1, "checksum mismatch"),
        ("bitflip", tmp / "bitflip.qis2", 1, "checksum mismatch")):
    code, log = run(["sim", str(path)])
    ok = code == want_exit and (needle is None or needle in log)
    sim_rows.append({"case": name, "want_exit": want_exit, "exit": code, "pass": ok})
    if not ok:
        sim_fail.append(name)

# 目标实现不了的东西仍然拒绝, 且诊断要指名缺什么 (纹理资源必须是字面量 id)
optin_code, optin_log = run(["compile", str(HERE / "probes" / "capability_tex_nonlit.qs"),
                             "-o", str(tmp / "optin.qis2")])
optin_ok = optin_code == 1 and "literal texture resource id" in optin_log
if not optin_ok:
    sim_fail.append("allow_encoding_gaps_optin")

emit_code, emit_log = run(["compile", str(HERE / "probes" / "control_clean.qs"),
                           "-o", str(tmp / "no_such_dir" / "out.qis2")])
emit_ok = emit_code == 1 and "cannot write output binary" in emit_log
emit_row = {"case": "unwritable_output", "exit": emit_code, "pass": emit_ok}
if not emit_ok:
    sim_fail.append("unwritable_output")

# ---- C. semantic neutrality vs the pre-contract baseline ----
base = json.loads((HERE / "baseline_hashes.json").read_text(encoding="utf-8-sig"))["rows"]
# 已裁决差异: 本审计中判定为"修复了错误码"的语义变更 (附缺陷号)。未列出的差异一律按回归处理。
adj_path = HERE / "adjudicated.json"
adjudicated = {}
if adj_path.exists():
    adjudicated = {r["file"]: r for r in json.loads(adj_path.read_text(encoding="utf-8"))["rows"]}
neutral_fail, accepted, header_only, known_change = [], 0, 0, []
identical = 0          # C51: 真正逐字节相同的文件 (流相同 且 整文件相同)
for row in base:
    out = tmp / "corpus.qis2"
    if out.exists():
        out.unlink()
    code, _ = run(["compile", str(ROOT / row["file"]), "-o", str(out)])
    if code != row["exit"]:
        item = {"file": row["file"], "baseline_exit": row["exit"], "now": code}
        if row["file"] in adjudicated:
            item["adjudicated"] = adjudicated[row["file"]]
            known_change.append(item)
        else:
            neutral_fail.append(item)
        continue
    if code == 0:
        accepted += 1
        s = sha16(stream_of(out))
        if s != row["stream_sha16"]:
            item = {"file": row["file"], "baseline_stream": row["stream_sha16"], "now": s}
            if row["file"] in adjudicated:
                item["adjudicated"] = adjudicated[row["file"]]
                known_change.append(item)
            else:
                neutral_fail.append(item)
        elif sha16(out.read_bytes()) != row["file_sha16"]:
            header_only += 1   # 仅头部版本字段不同 (校验和契约 v0x0300)
        else:
            identical += 1     # C51: 流相同 且 整文件相同

res = {"compiler": str(EXE.relative_to(ROOT)),
       "compile_probes": probe_rows, "compile_probes_failed": probe_fail,
       "binary_integrity": sim_rows + [
           {"case": "unimplementable_refused_precisely", "want_exit": 1, "exit": optin_code, "pass": optin_ok},
           emit_row], "binary_integrity_failed": sim_fail,
       "corpus_files": len(base), "corpus_accepted": accepted,
       "corpus_header_only_difference": header_only,
       "corpus_failures": neutral_fail,
       "corpus_adjudicated_changes": known_change,
       # C51: 这个字段以前是 `accepted - (exit 变更数)`, 与逐字节相同无关, 也从不查哈希。
       # 现在它数的是循环里真正判定为"流与整文件都与基线相同"的文件; 旧值另存一名以备对照。
       "corpus_byte_identical": identical,
       "corpus_stream_changed": sum(1 for c in known_change if "baseline_stream" in c),
       "corpus_exit_changed": sum(1 for c in known_change if "baseline_exit" in c),
       "corpus_legacy_byte_identical_field": accepted - len([c for c in known_change if "now" in c and c.get("now") == 0]),
       "verdict": "PASS" if not (probe_fail or sim_fail or neutral_fail) else "FAIL"}
(HERE / "DEFECT_CONTRACT_EVIDENCE.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: res[k] for k in ("verdict", "compile_probes_failed", "binary_integrity_failed",
                                      "corpus_files", "corpus_accepted",
                                      "corpus_header_only_difference", "corpus_failures")}, ensure_ascii=False))
for c in res["corpus_adjudicated_changes"]:
    a = c.get("adjudicated", {})
    print("  [ADJUDICATED %s] %s -- %s" % (a.get("defect", "?"), c["file"], a.get("reason", "")))
for r_ in probe_rows:
    print("  [%s] %-24s exit=%d" % ("PASS" if r_["pass"] else "FAIL", r_["probe"], r_["exit"]))
for r_ in sim_rows + [{"case": "unimplementable_refused_precisely", "want_exit": 1, "exit": optin_code, "pass": optin_ok}, emit_row]:
    print("  [%s] %-24s exit=%d" % ("PASS" if r_["pass"] else "FAIL", r_["case"], r_["exit"]))
