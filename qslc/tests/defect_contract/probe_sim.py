import subprocess, tempfile, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXE = ROOT / "target" / "release" / "qslc.exe"
tmp = Path(tempfile.mkdtemp(prefix="qslc_sim_"))
valid = tmp / "valid.qis2"
r = subprocess.run([str(EXE), "compile", str(HERE / "probes" / "control_clean.qs"), "-o", str(valid)],
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
print("compile valid -> exit", r.returncode, "size", valid.stat().st_size if valid.exists() else "MISSING")
data = bytearray(valid.read_bytes())
print("header:", data[:18].hex())
n_words = int.from_bytes(data[6:10], "little"); entry = int.from_bytes(data[10:18], "little")
print("n_words:", n_words, "entry:", entry)
bad = bytearray(data); bad[18] = 0x03          # unknown opcode on first instruction
p_bad = tmp / "corrupt_opcode.qis2"; p_bad.write_bytes(bad)
p_trunc = tmp / "truncated.qis2"; p_trunc.write_bytes(data[:-4])
for name, p in (("corrupt_opcode", p_bad), ("truncated", p_trunc), ("valid", valid)):
    s = subprocess.run([str(EXE), "sim", str(p)], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    out = ((s.stdout or "") + (s.stderr or "")).strip().replace("\n", " | ")[:160]
    print("%-15s sim exit=%s  %s" % (name, s.returncode, out))
