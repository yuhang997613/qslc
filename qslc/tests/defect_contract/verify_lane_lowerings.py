#!/usr/bin/env python3
"""verify_lane_lowerings.py - 向量方言降级的数值校验 (精确版, 无截断歧义).

操作数: A = ttc(1) = 64, B = ttc(2) = 128, ONE = pop_ptr(ttc(1),6) = 64>>6 = 1。
每个用例把结果 z 经 mac(z,z) 落到 64-bit 累加器 (ACC = z*z), 与 Python 独立算出的 z 比对;
所有用例的 z*z 都 < 2^32, 因此不存在截断巧合。
"""
import re, subprocess, tempfile, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXE = ROOT / "target" / "release" / "qslc.exe"

def compile_and_run(src, name):
    tmp = Path(tempfile.mkdtemp(prefix="lane_"))
    qs = tmp / (name + ".qs"); qs.write_text(src, encoding="utf-8")
    out = tmp / (name + ".qis2")
    c = subprocess.run([str(EXE), "compile", str(qs), "-o", str(out)], capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    if c.returncode != 0:
        return None, (c.stdout or "") + (c.stderr or "")
    s = subprocess.run([str(EXE), "sim", str(out), "--dump"], capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    txt = (s.stdout or "") + (s.stderr or "")
    m = re.search(r"ACC=0x([0-9A-Fa-f]{16})", txt)
    return ((int(m.group(1), 16) & 0xFFFFFFFF) if m else None), txt

PRE = "    let one: scalar = pop_ptr(ttc(1), 6);\n"
ONES4 = "float4(one, one, one, one)"
ONES3 = "float3(one, one, one)"
A, B = 64, 128
CASES = [
    ("dot",   4 * A * B,
     f"fn main() {{\n{PRE}    let a: scalar = ttc(1); let b: scalar = ttc(2);"
     f" let v: float4 = float4(a, b, a, b); let w: float4 = float4(b, a, b, a);"
     f" let z: scalar = dot(v, w); __PARK__ barrier; return z;\n}}"),
    ("mul",   4 * A * B,
     f"fn main() {{\n{PRE}    let a: scalar = ttc(1); let b: scalar = ttc(2);"
     f" let v: float4 = float4(a, b, a, b); let w: float4 = float4(b, a, b, a);"
     f" let m: float4 = mul(v, w); let z: scalar = dot(m, {ONES4}); __PARK__ barrier; return z;\n}}"),
    ("cross", 4096 + 4096 - 12288,
     f"fn main() {{\n{PRE}    let a: scalar = ttc(1); let b: scalar = ttc(2);"
     f" let x: float3 = float3(a, b, a); let y: float3 = float3(b, a, a);"
     f" let c: float3 = cross(x, y); let z: scalar = dot(c, {ONES3}); __PARK__ barrier; return z;\n}}"),
    ("lerp",  4 * B,
     f"fn main() {{\n{PRE}    let a: scalar = ttc(1); let b: scalar = ttc(2); let t: scalar = one;"
     f" let v: float4 = float4(a, a, a, a); let w: float4 = float4(b, b, b, b);"
     f" let l: float4 = lerp(v, w, t); let z: scalar = dot(l, {ONES4}); __PARK__ barrier; return z;\n}}"),
    ("clamp", 4 * A,
     f"fn main() {{\n{PRE}    let a: scalar = ttc(1); let b: scalar = ttc(2);"
     f" let x: float4 = float4(b, a, b, a); let lo: float4 = float4(ttc(0), ttc(0), ttc(0), ttc(0));"
     f" let hi: float4 = float4(a, a, a, a);"
     f" let c: float4 = clamp(x, lo, hi); let z: scalar = dot(c, {ONES4}); __PARK__ barrier; return z;\n}}"),
    ("saturate", 4,
     f"fn main() {{\n{PRE}    let b: scalar = ttc(2); let x: float4 = float4(b, b, b, b);"
     f" let s: float4 = saturate(x); let z: scalar = dot(s, {ONES4}); __PARK__ barrier; return z;\n}}"),
]
PARK = "let __park: scalar = mac(z, z); "
results = []
for name, z_expect, tmpl in CASES:
    src = tmpl.replace("__PARK__", PARK)
    acc, log = compile_and_run(src, name)
    if acc is None:
        results.append({"op": name, "status": "COMPILE_ERROR", "log": log.strip()[:220]}); continue
    want = (z_expect * z_expect) & 0xFFFFFFFF
    results.append({"op": name, "status": "PASS" if acc == want else "MISMATCH",
                    "expected_z": z_expect, "expected_acc": want, "observed_acc": acc})
print(json.dumps(results, indent=1))
(HERE / "LANE_VERIFICATION.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
print("PASS:", sum(1 for r in results if r["status"] == "PASS"), "/", len(results))