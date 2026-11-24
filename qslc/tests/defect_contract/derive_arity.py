import re, json, collections, subprocess
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # defect_contract -> tests -> qslc -> WeaveSummer
EXE = ROOT / "target" / "release" / "qslc.exe"
BUILTINS = set("""qq qft qwt qent wconv watt wpool wnorm wtex wrt wrop wgeo wst wblt wpres wdepth wcb wsync
wvconstruct wvswiz wdot wvcross wvnorm wvlerp wvsat wvclamp wvmul wvadd wvdiscard wpmat
msp mrt mac mma sec_hmac sec_intent sec_filter pqc_kem pqc_sign qkd_detect
hyb_hadd hyb_hmul hyb_hmac hyb_hpack hyb_hunpack hyb_h2log
ttc ttm ttq pop_poe pop_ptr pop_pqc emq_rabi emq_cpmg beq bne jmp jal barrier""".split())

def split_args(s):
    if not s.strip(): return 0
    d = 0; n = 1
    for ch in s:
        if ch in "([{": d += 1
        elif ch in ")]}": d -= 1
        elif ch == "," and d == 0: n += 1
    return n

files = [p for p in ROOT.rglob("*.qs") if "_probe_" not in p.name and "defect_contract" not in str(p)]
ok_files, agg = [], collections.defaultdict(collections.Counter)
import tempfile, os
tmp = Path(tempfile.mkdtemp())
for p in files:
    r = subprocess.run([str(EXE), "compile", str(p), "-o", str(tmp / "o.qis2")],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    if r.returncode == 0:
        ok_files.append(p)
        txt = re.sub(r"//[^\n]*", "", p.read_text(encoding="utf-8", errors="ignore"))
        for m in re.finditer(r"\b([a-z_][a-z0-9_]*)\s*\(", txt):
            name = m.group(1)
            if name not in BUILTINS: continue
            i = m.end(); d = 1; buf = []
            while i < len(txt) and d:
                if txt[i] in "([{": d += 1
                elif txt[i] in ")]}": d -= 1
                if d: buf.append(txt[i])
                i += 1
            agg[name][split_args("".join(buf))] += 1

table = {n: [min(agg[n]), max(agg[n]), sum(agg[n].values())] for n in sorted(agg)}
json.dump({"compiling_files": len(ok_files), "scanned_files": len(files), "builtin_arity_band": table,
           "note": "min..max arity observed among programs that the compiler currently accepts"},
          open(HERE / "ARITY_FACTS.json", "w"), indent=1, ensure_ascii=False)
print("files:", len(files), " accepted:", len(ok_files), " distinct builtins used:", len(table))
for n, v in table.items():
    print("  %-14s %d..%d (%d calls)" % (n, v[0], v[1], v[2]))
