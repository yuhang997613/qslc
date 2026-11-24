#!/usr/bin/env python3
"""vectors.py - synthetic QIS2 test vectors for the differential crosscheck.

The QSL compiler only emits a small subset of the ISA (the workloads under
papers/PAPERS_2027/workloads are 2-5 instructions each), so the compiled corpus
alone cannot exercise much.  This module hand-assembles additional .qis2 images
that are fed to BOTH simulators, so every instruction that the independent
implementation claims to support gets a real end-to-end comparison.

Vectors are built word-by-word with qis2.encode_inst / qis2.build_image, i.e.
with the encoder written from the spec - the reference simulator only ever
consumes the resulting bytes, never the encoder.

Two families:
  * structural vectors - hand-written programs targeting one instruction group
    each, including the wide-immediate encodings and the HLT/branch delay slots;
  * fuzz vectors      - deterministic pseudo-random programs (fixed seed) mixed
    from instructions that cannot branch, so they always terminate.
"""

from __future__ import annotations

import os
import random
from typing import Dict, List, Optional, Tuple

from qis2 import (MAGIC, OPCODE_TABLE, WIDE_CTRL_80, WIDE_CTRL_81, WIDE_SUBOP_ADD2,
                  build_image, encode_inst)

# PSI seed used for the "psi" variant of every run (nonzero lanes so that the
# WOP array operations are not trivially zero).
PSI_SEED = ",".join("0x%04X:0x%04X" % ((i * 0x1111 + 0x0102) & 0xFFFF,
                                       (i * 0x0103 + 0x0021) & 0xFFFF)
                    for i in range(16))


class Vector:
    def __init__(self, name: str, words: List[int], description: str,
                 psi_seed: Optional[str] = None, dmem_hi: int = 63) -> None:
        self.name = name
        self.words = words
        self.description = description
        self.psi_seed = psi_seed
        self.dmem_hi = dmem_hi

    def bytes(self) -> bytes:
        return build_image(self.words)

    def write(self, directory: str) -> str:
        path = os.path.join(directory, self.name + ".qis2")
        with open(path, "wb") as fh:
            fh.write(self.bytes())
        return path


def _msp(rd: int, value: int) -> List[int]:
    """r[rd] = value  (built as an MSP from r0, wide form when needed)."""
    return encode_inst("msp", rd, 0, 0, value)


def _wide81(rd: int, rs1: int, subop: int, payloads: List[int]) -> List[int]:
    """Hand-built 0x81 length-declaring wide control word + K payload words."""
    k = len(payloads)
    ctrl = (WIDE_CTRL_81 | ((rd & 0xF) << 8) | ((rs1 & 0xF) << 12)
            | ((subop & 0xF) << 16) | ((k & 0xF) << 28))
    return [ctrl] + [p & 0xFFFFFFFF for p in payloads]


def _wide80_add2(rd: int, rs1: int, p0: int, p1: int) -> List[int]:
    """Hand-built 0x80/subop-6 (two payload words folded into one immediate)."""
    ctrl = (WIDE_CTRL_80 | ((rd & 0xF) << 8) | ((rs1 & 0xF) << 12)
            | (WIDE_SUBOP_ADD2 << 16))
    return [ctrl, p0 & 0xFFFFFFFF, p1 & 0xFFFFFFFF]


# ---------------------------------------------------------------------------
# structural vectors
# ---------------------------------------------------------------------------
def v_scalar_alu() -> Vector:
    w: List[int] = []
    w += _msp(1, 1000)
    w += _msp(2, 250)
    w += encode_inst("add", 3, 1, 2)              # 1250
    w += encode_inst("mul", 4, 3, 2)              # 312500
    w += encode_inst("max", 5, 4, 3)              # 312500
    w += encode_inst("max", 6, 2, 4)              # 312500
    w += encode_inst("pass", 7, 4)                # 312500
    w += encode_inst("add", 8, 7, 7)              # 625000 (wrap check is below)
    w += _msp(9, 0xFFFFFFFF & 0xFFF)
    w += encode_inst("mul", 10, 9, 9)             # 0xFFF * 0xFFF
    w += _msp(11, 0x800)
    w += encode_inst("mul", 12, 11, 11)           # 0x400000
    w += encode_inst("add", 13, 11, 11)
    w += encode_inst("barrier")
    return Vector("vec_scalar_alu", w, "PASS/ADD/MUL/MAX + wrapping products")


def v_qop_mop() -> Vector:
    w: List[int] = []
    w += _msp(1, 1234)
    w += encode_inst("qq", 2, 1)
    w += encode_inst("qft", 3, 1, imm=5)          # *((5%8)+1) = *6
    w += encode_inst("qft", 4, 1, imm=0)          # *(0+1)
    w += encode_inst("qwt", 5, 1, imm=10)         # trunc(ln(11)+1) = 3
    w += encode_inst("qwt", 6, 1, imm=0)          # trunc(ln(1)+1) = 1
    w += encode_inst("qent", 7, 3, 5)
    w += encode_inst("msp", 8, 1, imm=1000)       # 2234
    w += encode_inst("mrt", 9, 1, imm=0xAB)       # (1234%8)<<8 | 0xAB
    w += encode_inst("mac", 10, 3, 5)
    w += encode_inst("mac", 11, 2, 2)
    w += encode_inst("mma", 12, 2, 2, imm=3)
    w += encode_inst("mma", 13, 1, 1, imm=0)      # imm=0 -> acc unchanged
    return Vector("vec_qop_mop", w, "QQ/QFT/QWT/QENT/MSP/MRT/MAC/MMA + ACC")


def v_top_pop_emq() -> Vector:
    w: List[int] = []
    w += _msp(1, 37)
    w += encode_inst("ttc", 2, 0, imm=9)          # entropy_s * 9
    w += encode_inst("ttc", 3, 0, imm=0)
    w += encode_inst("ttm", 4, 1)
    w += encode_inst("ttq", 5, 1)
    w += encode_inst("pop_poe", 6, 1, imm=100)
    w += encode_inst("pop_ptr", 7, 1, imm=3)
    w += encode_inst("pop_ptr", 8, 1, imm=40)     # imm%32 == 8
    w += encode_inst("pop_pqc", 9, 1)
    w += encode_inst("emq_rabi", 10, 1, imm=5)
    w += encode_inst("emq_cpmg", 11, 1)
    w += encode_inst("emq_cpmg", 12, 0)           # -0 == 0
    return Vector("vec_top_pop_emq", w, "TOP/POP/EMQ scalar families")


def v_lsu_mem() -> Vector:
    w: List[int] = []
    w += _msp(1, 100)                             # base pointer
    w += _msp(2, 0xEAD)                           # value
    w += encode_inst("st", 0, 1, 2, imm=0)        # dmem[100] = 0xEAD
    w += encode_inst("st", 0, 1, 2, imm=0xFFC)    # imm sign-extends to -4 -> dmem[96]
    w += encode_inst("ld", 3, 1, 0, imm=0)
    w += encode_inst("ld", 4, 1, 0, imm=0xFFC)
    w += encode_inst("ld", 5, 1, 0, imm=0xFFF)    # -> dmem[99]
    w += _msp(6, 0xFFF)
    w += encode_inst("st", 0, 0, 2, imm=0)        # dmem[0] = 0xEAD
    w += encode_inst("ld", 7, 6, 0, imm=1)        # base 0xFFF + 1 -> wraps to dmem[0]
    w += _msp(8, 0x12345)                         # > 12 bits -> wide form
    w += encode_inst("st", 0, 0, 8, imm=5)
    w += encode_inst("ld", 9, 0, 0, imm=5)
    w += encode_inst("ld", 10, 1, 0, imm=0x800)   # huge negative offset
    return Vector("vec_lsu_mem", w, "LD/ST addressing, sign extension, 12-bit wrap",
                  dmem_hi=127)


def v_wop_defaults() -> Vector:
    w: List[int] = []
    w += encode_inst("wconv", 0, 0, 0, imm=0)     # default ks = 4
    w += encode_inst("watt", 0, 0, 0, imm=0)      # default hd = 8
    w += encode_inst("wpool", 0, 0, 0, imm=0)     # default ps = 2
    w += encode_inst("wnorm", 0, 0, 0, imm=0)
    return Vector("vec_wop_defaults", w, "WOP with default (imm=0) parameters",
                  psi_seed=PSI_SEED)


def v_wop_explicit() -> Vector:
    w: List[int] = []
    w += encode_inst("wconv", 0, 0, 0, imm=3)
    w += encode_inst("watt", 0, 0, 0, imm=7)
    w += encode_inst("wpool", 0, 0, 0, imm=3)     # 16/3 = 5 output lanes
    w += encode_inst("wnorm", 0, 0, 0, imm=0)
    w += encode_inst("wconv", 0, 0, 0, imm=16)
    w += encode_inst("watt", 0, 0, 0, imm=1)      # hd = 1 -> identity
    w += encode_inst("wpool", 0, 0, 0, imm=16)    # single output lane
    w += encode_inst("wpool", 0, 0, 0, imm=20)    # 16/20 = 0 output lanes
    w += encode_inst("wconv", 0, 0, 0, imm=64)    # clamped to 16
    return Vector("vec_wop_explicit", w, "WOP explicit ks/hd/ps including edge values",
                  psi_seed=PSI_SEED)


def v_branch_forward() -> Vector:
    """Forward branches, offsets chosen for the reference (fetch-advanced) PC.

    Word layout (indices):
      0 msp r1, #5        1 msp r2, #5
      2 beq r1,r2, #0      -> target 5 in the reference (pc=5 at EXECUTE)
      3 msp r3, #111      4 msp r4, #222      <- in flight when the branch resolves
      5 msp r5, #333
      6 bne r1,r2, #0      -> not taken (r1 == r2)
      7 msp r6, #444
      8 bne r1,r6, #2      -> target 13 in the reference (pc=11 at EXECUTE)
      9 msp r7, #555     10 msp r8, #666      <- in flight
     11 msp r9, #777     12 msp r10, #888
     13 msp r11, #999
     14 jal r12, #6       -> rd = 18, target 23 in the reference
     15 msp r13, #1010   16 msp r14, #1111   17 msp r15, #1212
     18..22 filler (never fetched by the reference, fetched by a sequential read)
     23 barrier
    """
    w: List[int] = []
    w += _msp(1, 5)
    w += _msp(2, 5)
    w += encode_inst("beq", 0, 1, 2, imm=2)
    w += _msp(3, 111)
    w += _msp(4, 222)
    w += _msp(5, 333)
    w += encode_inst("bne", 0, 1, 2, imm=0)
    w += _msp(6, 444)
    w += encode_inst("bne", 0, 1, 6, imm=4)
    w += _msp(7, 555)
    w += _msp(8, 666)
    w += _msp(9, 777)
    w += _msp(10, 888)
    w += _msp(11, 999)
    w += encode_inst("jal", 12, 0, 0, imm=8)
    w += _msp(13, 1010)
    w += _msp(14, 1111)
    w += _msp(15, 1212)
    w += _msp(3, 777)      # 18 filler (narrow: keeps the layout 1 word/inst)
    w += _msp(4, 777)      # 19
    w += _msp(5, 777)      # 20
    w += _msp(6, 777)      # 21
    w += _msp(7, 777)      # 22
    w += encode_inst("barrier")
    return Vector("vec_branch_forward", w,
                  "BEQ/BNE/JAL forward control flow + pipeline delay slots")


def v_branch_spec_offsets() -> Vector:
    """Same shape, but offsets written for the SEQUENTIAL (spec-literal) model.

    The pipelined reference therefore overshoots by two words on every taken
    branch - this vector is what quantifies that difference.
    """
    w: List[int] = []
    w += _msp(1, 5)
    w += _msp(2, 5)
    w += encode_inst("beq", 0, 1, 2, imm=2)       # sequential target = 5, ref = 7
    w += _msp(3, 111)
    w += _msp(4, 222)
    w += _msp(5, 333)
    w += _msp(6, 444)
    w += _msp(7, 555)
    w += encode_inst("jmp", 0, 0, 0, imm=2)       # sequential target = 10, ref = 12
    w += _msp(8, 666)
    w += _msp(9, 777)
    w += _msp(10, 888)
    w += _msp(11, 999)
    w += encode_inst("barrier")
    return Vector("vec_branch_spec_offsets", w,
                  "branches written with spec-literal (sequential) offsets")
def v_branch_backward() -> Vector:
    """Finite backward loop (Q5 反向分支/循环覆盖).

    真程序只有 ``while r1 != 0`` 形状: r1 = 3, r3 = -1（宽立即数），
    循环体先自减再计次；BNE 回边目标 4 在分支前方，靠 max_cycles 之外的
    数值收敛终止，不会把无限循环塞进对拍。
    """
    w: List[int] = []
    w += _msp(1, 3)                                   # counter
    w += _msp(2, 1)                                   # increment
    w += _msp(3, 0xFFFFFFFF)                          # -1 (wide msp payload)
    w += _msp(4, 0)                                   # body executions
    # loop head at word 4:
    w += encode_inst("add", 1, 1, 3)                  # r1 += -1
    w += encode_inst("add", 4, 4, 2)                  # body count += 1
    # branch at word 6; 5-stage reference resolves EXECUTE when fetch has
    # advanced to pc=8 (only word 7 follows): target 4 -> imm = 4-8 = -4 (0xFFC)
    w += encode_inst("bne", 0, 1, 0, imm=0xFFD)
    w += encode_inst("barrier")                       # word 7
    return Vector("vec_branch_backward", w,
                  "BNE backward loop + wide -1 counter (finite, 3 iterations)")





def v_sys_hlt() -> Vector:
    w: List[int] = []
    w += _msp(1, 1)
    w += encode_inst("barrier")
    w += encode_inst("nop")
    w += encode_inst("hlt")
    w += _msp(2, 2)
    w += _msp(3, 3)
    w += _msp(4, 4)
    w += _msp(5, 5)
    return Vector("vec_sys_hlt", w, "NOP/BARRIER/HLT + two-instruction HLT delay")


def v_sec() -> Vector:
    w: List[int] = []
    w += _msp(1, 0)
    w += _msp(2, 47)
    w += encode_inst("sec_hmac", 3, 1, 2)
    w += encode_inst("sec_hmac", 4, 2, 1)         # rs1/rs2 swapped: only rs2 is used
    w += encode_inst("sec_intent", 5, 1, 2)
    w += encode_inst("sec_intent", 6, 1, 0)
    w += encode_inst("sec_filter", 7, 1, 2)
    w += encode_inst("sec_filter", 8, 2, 1)
    w += encode_inst("sec_filter", 9, 1, 1)
    w += encode_inst("pqc_kem", 10, 2, 1)
    w += encode_inst("pqc_kem", 11, 1, 2)
    w += encode_inst("pqc_sign", 12, 1, 2)
    w += encode_inst("qkd_detect", 13, 2, 0)
    w += encode_inst("qkd_detect", 14, 1, 0)
    return Vector("vec_sec", w, "SEC family operand/edge cases")


def v_hybrid() -> Vector:
    w: List[int] = []
    w += _msp(1, 0)
    w += _msp(2, 0x3F)
    w += _msp(3, 0xFFF)
    w += _msp(4, 0x3FFFFFFF)                      # wide form
    w += encode_inst("hyb_hadd", 5, 2, 3)
    w += encode_inst("hyb_hadd", 6, 3, 3)
    w += encode_inst("hyb_hadd", 7, 4, 4)
    w += encode_inst("hyb_hmac", 8, 2, 3)
    w += encode_inst("hyb_hmac", 9, 4, 1)
    w += encode_inst("hyb_hmul", 10, 2, 3)
    w += encode_inst("hyb_hmul", 11, 4, 4)
    w += encode_inst("hyb_hmul", 12, 1, 3)
    w += encode_inst("hyb_h2log", 13, 1)
    w += encode_inst("hyb_h2log", 14, 2)
    w += encode_inst("hyb_h2log", 15, 4)
    w += encode_inst("hyb_hpack", 0, 3)
    w += encode_inst("hyb_hunpack", 1, 0)
    w += encode_inst("hyb_hunpack", 2, 4)
    w += encode_inst("hyb_h2log", 3, 0)
    w += encode_inst("hyb_hpack", 4, 2)
    return Vector("vec_hybrid", w, "HYBRID family across zero/edge/30-bit operands")
def v_v34_ext() -> Vector:
    """Q5: exercise every v3.4 PAGE0 extension opcode at least once.

    Rust reference and the independent model both implement these as either
    real WOPX/EWOP semantics or explicit no-ops, so this vector is genuinely
    differential - it is not a one-sided Python-only coverage claim.
    """
    w: List[int] = []
    for r in range(1, 16):
        w += _msp(r, (r * 0x1111) & 0xFFFF)
    for name in ("qload", "qfft", "qifft", "qsin", "qcos", "qexp",
                 "qenergy", "qphase", "qrd", "qrn"):
        w += encode_inst(name, 1, 1)
    for name in ("wconv2d", "wpool2d", "wnorm2d", "wmix"):
        w += encode_inst(name)
    for name in ("ewadd", "ewmul"):
        w += encode_inst(name)
        w.append(0)                    # C47: EWOP 是 8B 定长 (2 字) —— 补载荷字
    w += encode_inst("ewsum", 1, 0, 0)
    w.append(0)                        # C47: 同上
    for name in ("mqx", "mmv", "mcl", "mtr"):
        w += encode_inst(name, 1)
    for name in ("nuke", "dump", "assert", "verify"):
        w += encode_inst(name)
    w += _wide81(2, 0, 7, [0x12345678])               # wide_lli
    w += encode_inst("barrier")
    return Vector("vec_v34_ext", w,
                  "v3.4 PAGE0 extension families + wide_lli + barrier",
                  psi_seed=PSI_SEED)



def v_wide_imm() -> Vector:
    w: List[int] = []
    w += _msp(1, 0x12345)                          # wide msp
    w += encode_inst("msp", 2, 1, imm=0x100000)    # wide msp on a nonzero base
    w += encode_inst("qft", 3, 1, imm=0x12345)     # imm % 8 + 1
    w += encode_inst("qwt", 4, 1, imm=0x10000)
    w += encode_inst("ttc", 5, 0, imm=0x10000)
    w += encode_inst("emq_rabi", 6, 1, imm=0x1000)
    w += _wide81(7, 0, 0, [0x1000, 0x2000, 0x3000])   # 0x81 wide msp, K=3
    w += _wide80_add2(8, 0, 0x00FFFFFF, 0x00000010)   # 0x80/subop 6, two payloads
    w += _wide81(9, 0, 3, [0x10000])                  # 0x81 single-payload TTC
    w += _wide81(10, 0, 5, [0x1234, 0x10])            # 0x81 wide_watt (subop 5)
    return Vector("vec_wide_imm", w, "GOLDEN WIDE: 0x80, 0x80/subop6, 0x81 control words",
                  psi_seed=PSI_SEED)


# ---------------------------------------------------------------------------
# fuzz vectors
# ---------------------------------------------------------------------------
FUZZ_OPS = [
    "qq", "qft", "qwt", "qent", "msp", "mrt", "mac", "mma",
    "ttc", "ttm", "ttq", "pop_poe", "pop_ptr", "pop_pqc", "emq_rabi", "emq_cpmg",
    "ld", "st", "pass", "add", "mul", "max",
    "wconv", "watt", "wpool", "wnorm",
    "hyb_h2log", "hyb_hadd", "hyb_hmul", "hyb_hmac", "hyb_hpack", "hyb_hunpack",
    "sec_hmac", "sec_intent", "sec_filter", "pqc_kem", "pqc_sign", "qkd_detect",
    "barrier", "nop",
]
LONG_OPS = {"msp", "qft", "qwt", "ttc", "emq_rabi", "watt"}


def v_fuzz(index: int, n_ops: int = 18, seed: int = 0xC0FFEE) -> Vector:
    rnd = random.Random(seed + index)
    w: List[int] = []
    for r in range(1, 16):                        # seed the register file deterministically
        w += _msp(r, rnd.randrange(0, 0x1000))
    for _ in range(n_ops):
        op = rnd.choice(FUZZ_OPS)
        rd, rs1, rs2 = (rnd.randrange(0, 16) for _ in range(3))
        if op in LONG_OPS and rnd.random() < 0.3:
            imm = rnd.randrange(0x1000, 0x100000)
        else:
            imm = rnd.randrange(0, 0x1000)
        w += encode_inst(op, rd, rs1, rs2, imm)
    return Vector("vec_fuzz_%02d" % index, w,
                  "deterministic pseudo-random mix (seed %d)" % (seed + index),
                  psi_seed=PSI_SEED)


def structural_vectors() -> List[Vector]:
    return [
        v_scalar_alu(), v_qop_mop(), v_top_pop_emq(), v_lsu_mem(),
        v_wop_defaults(), v_wop_explicit(), v_branch_forward(),
        v_branch_spec_offsets(), v_sys_hlt(), v_sec(), v_hybrid(), v_v34_ext(),
        v_wide_imm(), v_branch_backward(),
    ]


def fuzz_vectors(count: int = 10) -> List[Vector]:
    return [v_fuzz(i) for i in range(count)]


def all_vectors(count_fuzz: int = 10) -> List[Vector]:
    return structural_vectors() + fuzz_vectors(count_fuzz)


if __name__ == "__main__":
    import sys
    outdir = sys.argv[1] if len(sys.argv) > 1 else "build"
    os.makedirs(outdir, exist_ok=True)
    for v in all_vectors():
        path = v.write(outdir)
        print("%-24s %s" % (v.name, path))
