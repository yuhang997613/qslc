#!/usr/bin/env python3
"""compare_pre_post.py <pre.exe> <post.exe> - 契约引入前后的语义级对照.

字节级对照会被"版本号提升"污染, 所以这里比三层:
  1. 退出码 (必须 76/76 一致)
  2. 指令流字节 (QIS2 头部 18 字节之后的 4*n_words 字节) —— 真正的程序语义
  3. 整文件 (允许只因头部版本字段不同而不同)
"""
import hashlib, subprocess, sys, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

def stream(p: Path):
    d = p.read_bytes()
    if len(d) < 18 or d[:4] != b"QIS2":
        return None
    n = int.from_bytes(d[6:10], "little")
    return d[18:18 + 4 * n]

def run(exe, src, out):
    r = subprocess.run([str(exe), "compile", str(src), "-o", str(out)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    return r.returncode

def h(b):
    return hashlib.sha256(b).hexdigest()[:16].upper() if b is not None else "none"

pre, post = Path(sys.argv[1]), Path(sys.argv[2])
files = [p for p in ROOT.rglob("*.qs") if "_probe_" not in p.name and "defect_contract" not in str(p)]
tmp = Path(tempfile.mkdtemp(prefix="qslc_cmp_"))
exit_mismatch, stream_mismatch, file_same, both_ok = [], [], 0, 0
for f in files:
    o1, o2 = tmp / "a.qis2", tmp / "b.qis2"
    for o in (o1, o2):
        if o.exists(): o.unlink()
    c1, c2 = run(pre, f, o1), run(post, f, o2)
    if c1 != c2:
        exit_mismatch.append((str(f.relative_to(ROOT)), c1, c2))
        continue
    if c1 == 0:
        both_ok += 1
        s1, s2 = stream(o1), stream(o2)
        if h(s1) != h(s2):
            stream_mismatch.append((str(f.relative_to(ROOT)), h(s1), h(s2)))
        if o1.read_bytes() == o2.read_bytes():
            file_same += 1
print("files:", len(files))
print("accepted by both:", both_ok)
print("exit-code mismatches:", len(exit_mismatch), exit_mismatch[:5])
print("instruction-stream mismatches:", len(stream_mismatch), stream_mismatch[:5])
print("byte-identical whole files:", file_same)
print("VERDICT:", "PASS (semantics unchanged)" if not exit_mismatch and not stream_mismatch else "FAIL")
