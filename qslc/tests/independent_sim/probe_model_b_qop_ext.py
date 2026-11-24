#!/usr/bin/env python3
"""Probe model B (qslc/tests/independent_sim/isa_sim.py) against the adjudicated readings.

A fast, direct check of the ten QOP extension ops on fixed vectors, before the slow
end-to-end harness.  Prints a per-op verdict.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "qslc" / "tests" / "independent_sim"))
sys.path.insert(0, str(ROOT / "papers" / "OOPSLA2027R1_QSL" / "extern"))

import isa_sim          # noqa: E402
import qwave_ext as EXT  # noqa: E402


class Ins:
    """Minimal stand-in for the qis2 Instruction the semantics take."""

    def __init__(self, opcode, rd=1, rs1=2, rs2=0, imm=0):
        self.opcode = opcode
        self.rd = rd
        self.rs1 = rs1
        self.rs2 = rs2
        self.imm = imm
        self.wide_subop = None


def run_b(opcode, re, im, imm=0, rs1val=0):
    st = isa_sim.QISState()
    st.psi_re[:] = [x & 0xFFFF for x in re]
    st.psi_im[:] = [x & 0xFFFF for x in im]
    st.gpr[2] = rs1val & 0xFFFFFFFF
    isa_sim.execute_instruction(st, Ins(opcode, rd=1, rs1=2, imm=imm))
    return [x & 0xFFFF for x in st.psi_re], [x & 0xFFFF for x in st.psi_im], st.gpr[1]


def main():
    # A field that exercises signs, wrap, ties and the 0x8000 corner.
    re = [0x8000, 0x7FFF, 0, 1, 0xFFFF, 1000, 0x8000, 500,
          0x4000, 0xC000, 12345, 0, 0xFFFF, 0x0001, 0x8000, 30000]
    im = [0x8000, 0, 0x7FFF, 0xFFFF, 1, 0, 0x8000, 0,
          0xC000, 0x4000, 0, 99, 0x0002, 0xFFFF, 0x1234, 0]
    checks = [
        (0x01, "qload", lambda: (EXT.ref_qload(re, im, 0, {"rs1": 0x1234})["re"].tolist(),
                                 EXT.ref_qload(re, im, 0, {"rs1": 0x1234})["im"].tolist(), None), 0x1234),
        (0x02, "qfft", lambda: (EXT.ref_qfft(re, im)["re"].tolist(),
                                EXT.ref_qfft(re, im)["im"].tolist(), None), 0),
        (0x03, "qifft", lambda: (EXT.ref_qifft_golden(re, im)["re"].tolist(),
                                 EXT.ref_qifft_golden(re, im)["im"].tolist(), None), 0),
        (0x05, "qsin", lambda: (EXT.ref_qsin(re, im)["re"].tolist(),
                                EXT.ref_qsin(re, im)["im"].tolist(), None), 0),
        (0x06, "qcos", lambda: (EXT.ref_qcos(re, im)["re"].tolist(),
                                EXT.ref_qcos(re, im)["im"].tolist(), None), 0),
        (0x07, "qexp", lambda: (EXT.ref_qexp(re, im)["re"].tolist(),
                                EXT.ref_qexp(re, im)["im"].tolist(), None), 0),
        (0x09, "qenergy", lambda: (None, None, int(EXT.ref_qenergy(re, im)["gpr"])), 0),
        (0x0A, "qphase", lambda: (None, None, int(EXT.ref_qphase_golden(re, im)["gpr"])), 0),
        (0x0B, "qrd", lambda: (EXT.ref_qrd_golden(re, im)["re"].tolist(),
                               EXT.ref_qrd_golden(re, im)["im"].tolist(), None), 0),
        (0x0D, "qrn", lambda: (EXT.ref_qrn(re, im, 7)["re"].tolist(),
                               EXT.ref_qrn(re, im, 7)["im"].tolist(), None), 7),
    ]
    bad = 0
    for opcode, name, ref_fn, imm in checks:
        want_re, want_im, want_gpr = ref_fn()
        got_re, got_im, got_gpr = run_b(opcode, re, im, imm=imm, rs1val=0x1234)
        ok = True
        if want_re is not None and [x & 0xFFFF for x in want_re] != got_re:
            ok = False
        if want_im is not None and [x & 0xFFFF for x in want_im] != got_im:
            ok = False
        if want_gpr is not None and (int(want_gpr) & 0xFFFFFFFF) != (got_gpr & 0xFFFFFFFF):
            ok = False
        print("%-8s 0x%02X  %s" % (name, opcode, "OK" if ok else "MISMATCH"))
        if not ok:
            bad += 1
            if want_re is not None:
                print("   want re", [hex(x & 0xFFFF) for x in want_re])
                print("   got  re", [hex(x) for x in got_re])
            if want_im is not None:
                print("   want im", [hex(x & 0xFFFF) for x in want_im])
                print("   got  im", [hex(x) for x in got_im])
            if want_gpr is not None:
                print("   want gpr", want_gpr, "got", got_gpr)
    print("\nmodel B vs adjudicated reference: %d/%d ops agree" % (len(checks) - bad, len(checks)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
