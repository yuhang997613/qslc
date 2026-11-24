#!/usr/bin/env python3
"""isa_sim.py - independent QIS-1 instruction semantics + execution model.

Two things live here:

1. INSTRUCTION SEMANTICS (execute_instruction).  Written from the semantic
   column of docs/QIS_ISA_SPEC.md section 2.  Where the spec gives only a
   one-line gloss ("PSI 数组自卷积", "权重完整性 HMAC", ...) the exact formula is
   not derivable from the document; for those instructions the reference source
   qslc/src/sim.rs was consulted and the row is tagged source="spec+sim.rs" in
   IMPLEMENTATION below.  Nothing here is a line-by-line transcription: every op
   is re-derived with explicit u32/u64/u16 wrapping, signed offsets and float
   rounding.

2. EXECUTION MODEL.  The spec does NOT define pipeline timing; it only mentions
   a PC.  The reference simulator (qslc/src/sim.rs) executes a 5-stage in-order
   pipeline whose PC is advanced at fetch.  As of the C40 fix the reference
   computes a branch target as ``index(branch) + 1 + sign_extend(imm)`` -- the
   convention written down in qis_rtl/qis_pipeline.v:907-914 -- and flushes the
   two younger stages on a taken branch (the RTL's branch_flush).  Two cores are
   therefore provided:

   * PipelinedCore  - reproduces the reference cycle-by-cycle (used for the
                      crosscheck, since it is the reference's observable
                      behaviour);
   * SequentialCore - the literal reading of the spec (one instruction per step,
                      branch offset relative to the next instruction).  Kept to
                      quantify how much the pipeline structure leaks into
                      architectural state.

   Register-file visibility is identical in both models (the pipeline's
   writeback of instruction k-1 happens before the execute of instruction k).
   Since the C40 fix both cores agree on architectural state as well; they now
   differ only in the reported cycle count (the two-cycle flush cost).

Register model (spec 1.1): 16 x u32 GPR, 16-lane PSI (re/im u16 each),
64-bit ACC, u16 PC, barrier counter, 3 entropy sources.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from qis2 import Instruction, QIS2Error, load as qis2_load

MASK32 = 0xFFFFFFFF
MASK64 = 0xFFFFFFFFFFFFFFFF
MASK16 = 0xFFFF
MASK12 = 0xFFF
DMEM_WORDS = 4096

ENTROPY_INIT = 64          # spec 2.4: "D9: RTL entropy model = sim init 64"

# ---------------------------------------------------------------------------
# float32 helpers (QWT performs its ln() in f32)
# ---------------------------------------------------------------------------
try:
    import numpy as _np
    _HAVE_NUMPY = True
except Exception:                                     # pragma: no cover
    _np = None
    _HAVE_NUMPY = False


def f32(x) -> float:
    if _HAVE_NUMPY:
        return float(_np.float32(x))
    import struct
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_ln(x: float) -> float:
    """Natural log of an f32, rounded back to f32 (mirrors Rust f32::ln)."""
    if _HAVE_NUMPY:
        return float(_np.log(_np.float32(x)))
    return f32(math.log(x))


def f32_to_u32(v: float) -> int:
    """Rust semantics of (f32 as u32): NaN -> 0, saturating, truncating."""
    if math.isnan(v):
        return 0
    if v <= 0.0:
        return 0
    if v >= 4294967296.0:
        return MASK32
    return int(v)


def qwt_factor(imm: int) -> int:
    """spec 2.1 QWT: f32 domain trunc(ln(imm + 1) + 1)."""
    return f32_to_u32(f32(f32_ln(f32(f32(imm) + f32(1.0))) + f32(1.0)))


def sign_extend_12(v: int) -> int:
    v &= MASK12
    return v - 0x1000 if v & 0x800 else v


# ---------------------------------------------------------------------------
# machine state
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# E7: five-domain coupled energy budget
# ---------------------------------------------------------------------------
# Aligned with qslc/src/domain_fsm.rs and the Coq target QIS_5Domain_Invariance.v:
# twelve coupling steps, no self-coupling, M<->E in both directions; a transfer charges
# BOTH ends; a refusal leaves the accounting untouched (so a rejected event's completed
# steps are what remains, not a rollback).
DOMAINS = ("P", "E", "M", "Q", "Th")
COUPLING_STEPS = ((0, 1), (1, 2), (2, 3), (3, 4), (4, 2), (2, 1),
                  (1, 0), (0, 3), (3, 2), (2, 4), (4, 1), (1, 3))
DOMAIN_BUDGET = 1_000_000
STATUS_BUDGET_EXHAUSTED = 0xE7
HAS_DOMAIN_BUDGET = True


class BudgetViolation(object):
    """Descriptor of a refused transfer (mirrors domain_fsm::BudgetViolation)."""

    __slots__ = ("domain", "requested", "remaining")

    def __init__(self, domain, requested, remaining):
        self.domain = domain
        self.requested = requested
        self.remaining = remaining

    def __repr__(self):
        return "BudgetViolation(domain=%s, requested=%d, remaining=%d)" % (
            DOMAINS[self.domain], self.requested, self.remaining)


class DomainEnergy(object):
    """Per-domain energy accounting with a hard budget."""

    __slots__ = ("energy", "budget", "log")

    def __init__(self, budget=None):
        self.budget = list(budget) if budget is not None else [DOMAIN_BUDGET] * 5
        self.energy = [0] * 5
        self.log = []

    def transfer(self, frm, to, amount):
        """Charge `amount` to both `frm` and `to`.  Returns None on success."""
        if frm == to:
            return BudgetViolation(frm, amount, 0)
        src_remaining = max(0, self.budget[frm] - self.energy[frm])
        dst_remaining = max(0, self.budget[to] - self.energy[to])
        if amount > src_remaining:
            return BudgetViolation(frm, amount, src_remaining)
        if amount > dst_remaining:
            return BudgetViolation(to, amount, dst_remaining)
        self.energy[frm] += amount
        self.energy[to] += amount
        self.log.append((frm, to, amount))
        return None

    def coupling_event(self, amount):
        """Run the twelve steps in order; the first refusal fails the whole event."""
        for frm, to in COUPLING_STEPS:
            bad = self.transfer(frm, to, amount)
            if bad is not None:
                return bad
        return None

    def total(self):
        return sum(self.energy)


class QISState:
    __slots__ = ("gpr", "psi_re", "psi_im", "pc", "status", "barrier",
                 "entropy_s", "entropy_t", "entropy_m", "acc", "dmem", "discard",
                 "xreg", "qreg", "qangle", "csr", "qsyn_epr", "qsyn_delegated",
                 # C40-补: 由执行核预先解析好的分支目标 (指令下标); None = 顺序执行。
                 "branch_dst", "branch_base_word", "branch_link", "branched",
                 # E7: 五域耦合能量账本
                 "domain")

    def __init__(self) -> None:
        self.gpr: List[int] = [0] * 16
        self.psi_re: List[int] = [0] * 16
        self.psi_im: List[int] = [0] * 16
        self.pc: int = 0
        self.status: int = 0
        self.barrier: int = 0
        self.entropy_s: int = ENTROPY_INIT
        self.entropy_t: int = ENTROPY_INIT
        self.entropy_m: int = ENTROPY_INIT
        self.acc: int = 0
        self.dmem: List[int] = [0] * DMEM_WORDS
        self.discard: bool = False
        # E7: five-domain coupled energy budget (see DomainEnergy above)
        self.domain: DomainEnergy = DomainEnergy()
        # v4.0 QSYN native-track state (deterministic, auditable model)
        self.xreg: List[int] = [0] * 16
        self.qreg: List[int] = [0] * 16
        self.qangle: List[float] = [0.0] * 16
        self.csr: Dict[int, int] = {0: 0, 1: 0x3}
        self.qsyn_epr: Dict[int, str] = {}
        self.qsyn_delegated: Dict[int, int] = {}

    def seed_psi(self, spec: str) -> int:
        """Same textual seed format as the reference's QSL_SIM_PSI variable."""
        n = 0
        for idx, lane in enumerate(spec.split(",")):
            if idx >= 16:
                raise ValueError("QSL_SIM_PSI: more than 16 lanes")
            lane = lane.strip()
            if not lane:
                continue
            re_s, sep, im_s = lane.partition(":")
            if not sep:
                raise ValueError("QSL_SIM_PSI: lane %d missing ':'" % idx)
            self.psi_re[idx] = int(re_s, 0) & MASK16
            self.psi_im[idx] = int(im_s, 0) & MASK16
            n += 1
        return n

    def snapshot(self, dmem_lo: int = 0, dmem_hi: int = -1, pipeline: int = 0) -> Dict[str, object]:
        if dmem_hi < 0:
            dmem_hi = dmem_lo
        return {
            "gpr": list(self.gpr),
            "psi_re": list(self.psi_re),
            "psi_im": list(self.psi_im),
            "pc": self.pc,
            "pipeline": pipeline,
            "status": self.status,
            "barrier": self.barrier,
            "acc": self.acc,
            "entropy": [self.entropy_s, self.entropy_t, self.entropy_m],
            "discard": self.discard,
            "dmem": {str(i): self.dmem[i] for i in range(dmem_lo, min(dmem_hi, DMEM_WORDS - 1) + 1)},
        }


# ---------------------------------------------------------------------------
# shared helpers used by the semantics table
# ---------------------------------------------------------------------------
def _set(st: QISState, rd: int, value: int, status: int) -> None:
    st.gpr[rd] = value & MASK32
    st.status = status


def _mac(st: QISState, ins: Instruction) -> None:
    st.acc = (st.acc + st.gpr[ins.rs1] * st.gpr[ins.rs2]) & MASK64
    st.gpr[ins.rd] = st.acc & MASK32
    st.status = 0x30


def _mma(st: QISState, ins: Instruction) -> None:
    st.acc = (st.acc + st.gpr[ins.rs1] * st.gpr[ins.rs2] * ins.imm) & MASK64
    st.gpr[ins.rd] = st.acc & MASK32
    st.status = 0x30


def _barrier(st: QISState, _ins: Instruction) -> None:
    st.barrier += 1
    st.status = 0x10


def _sec_filter(st: QISState, ins: Instruction) -> None:
    a = st.gpr[ins.rs1]
    b = st.gpr[ins.rs2]
    st.gpr[ins.rd] = 0 if (a != 0x80000000 and a < b) else 1
    st.status = 0xB0


def _pqc_kem(st: QISState, ins: Instruction) -> None:
    full = (st.gpr[ins.rs1] * 3329 + st.gpr[ins.rs2]) & MASK32
    st.gpr[ins.rd] = full % 3329
    st.status = 0xB0


def _pqc_sign(st: QISState, ins: Instruction) -> None:
    # Reference behaviour: (b mod 8380417) can never exceed 39*8380417, so the
    # comparison is vacuously false and rd is always 0.  Flagged in README.md as a
    # probable reference defect (unreachable threshold); reproduced here so the
    # differential test stays meaningful.
    b = st.gpr[ins.rs2]
    st.gpr[ins.rd] = 1 if (b % 8380417) > (39 * 8380417) else 0
    st.status = 0xB0


# ---------------------------------------------------------------------------
# WOP - 16-lane PSI array operations
# ---------------------------------------------------------------------------
def _wconv(st: QISState, ins: Instruction) -> None:
    ks = min(ins.imm if ins.imm > 0 else 4, 16)
    old_re = list(st.psi_re)
    old_im = list(st.psi_im)
    for k in range(16):
        acc_re = 0
        acc_im = 0
        for j in range(ks):
            if k + j < 16:
                acc_re = (acc_re + old_re[j] * old_re[k + j]) & MASK32
                acc_im = (acc_im + old_im[j] * old_im[k + j]) & MASK32
        st.psi_re[k] = (acc_re >> 8) & MASK16
        st.psi_im[k] = (acc_im >> 8) & MASK16
    st.status = 0x28


def _watt(st: QISState, ins: Instruction) -> None:
    hd = ins.imm if ins.imm > 0 else 8
    for k in range(16):
        st.psi_re[k] = (st.psi_re[k] * hd) & MASK16
        st.psi_im[k] = (st.psi_im[k] * hd) & MASK16
    st.status = 0x28


def _wpool(st: QISState, ins: Instruction) -> None:
    ps = ins.imm if ins.imm > 0 else 2
    if ps == 0:
        ps = 2
    n_out = 16 // ps
    old_re = list(st.psi_re)
    old_im = list(st.psi_im)
    for k in range(n_out):
        max_re = 0
        sum_im = 0
        for j in range(ps):
            idx = k * ps + j
            if idx < 16:
                if old_re[idx] > max_re:
                    max_re = old_re[idx]
                sum_im += old_im[idx]
        st.psi_re[k] = max_re & MASK16
        st.psi_im[k] = (sum_im // ps) & MASK16
    st.status = 0x28


def _wnorm(st: QISState, _ins: Instruction) -> None:
    norm = 0
    for k in range(16):
        norm = (norm + st.psi_re[k] * st.psi_re[k]) & MASK32
    if norm > 0:
        scale = 65536 // norm
        for k in range(16):
            st.psi_re[k] = (st.psi_re[k] * scale) & MASK16
            st.psi_im[k] = (st.psi_im[k] * scale) & MASK16
    st.status = 0x28
# ---------------------------------------------------------------------------
# v3.4 新增执行面：WOPX / EWOP（逐式镜像 qslc/src/sim.rs::exec_*）
# ---------------------------------------------------------------------------
def _wconv2d(st: QISState, _ins: Instruction) -> None:
    old_re = list(st.psi_re)
    old_im = list(st.psi_im)
    for gy in range(4):
        for gx in range(4):
            acc = 0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    sy = (gy + dy + 4) % 4
                    sx = (gx + dx + 4) % 4
                    acc += old_re[sy * 4 + sx]
            st.psi_re[gy * 4 + gx] = acc & MASK16
            st.psi_im[gy * 4 + gx] = old_im[gy * 4 + gx]
    st.status = 0x50


def _wpool2d(st: QISState, _ins: Instruction) -> None:
    old_re = list(st.psi_re)
    old_im = list(st.psi_im)
    st.psi_re = [0] * 16
    st.psi_im = [0] * 16
    for gy in (0, 2):
        for gx in (0, 2):
            m_re = 0
            acc_im = 0
            for dy in (0, 1):
                for dx in (0, 1):
                    v = old_re[(gy + dy) * 4 + (gx + dx)]
                    if v > m_re:
                        m_re = v
                    acc_im += old_im[(gy + dy) * 4 + (gx + dx)]
            st.psi_re[gy * 4 + gx] = m_re
            st.psi_im[gy * 4 + gx] = (acc_im >> 2) & MASK16
    st.status = 0x50


def _wnorm2d(st: QISState, _ins: Instruction) -> None:
    norm = 0
    for i in range(16):
        re = st.psi_re[i]
        norm = (norm + re * re) & MASK32
    if norm:
        scale = (0x10000 << 8) // norm
        for i in range(16):
            st.psi_re[i] = ((st.psi_re[i] * scale) >> 8) & MASK16
            st.psi_im[i] = ((st.psi_im[i] * scale) >> 8) & MASK16
    st.status = 0x50


def _ewadd(st: QISState, _ins: Instruction) -> None:
    for i in range(16):
        re = st.psi_re[i]
        im = st.psi_im[i]
        st.psi_re[i] = (re + im) & MASK16
    st.status = 0x50


def _ewmul(st: QISState, _ins: Instruction) -> None:
    for i in range(16):
        re = st.psi_re[i]
        im = st.psi_im[i]
        st.psi_re[i] = ((re * im) >> 8) & MASK16
    st.status = 0x50


def _ewsum(st: QISState, ins: Instruction) -> None:
    total = 0
    for i in range(16):
        total = (total + st.psi_re[i]) & MASK32
    st.gpr[ins.rd] = total
    st.status = 0x50


def _noop(st: QISState, _ins: Instruction) -> None:
    """v3.4 QOP/MOPX/SYS 扩展中与 Rust 参考一致的显式空操作。"""
    return None


def _qsyn_unsupported(st: QISState, ins: Instruction) -> None:
    raise QIS2Error(
        "QSYN %s has no independent execution semantics yet: the reference qslc "
        "simulator does not decode 0xF4; native VQPU/QISV track owns this page."
        % ins.mnemonic)





# ---------------------------------------------------------------------------
# HYBRID - 5 x 6-bit superdigit stream (base 48)
# ---------------------------------------------------------------------------
def _hyb_digit_stream(a: int, b: int) -> int:
    """Digit-serial add with carry; digits stay packed at bit offset 6*i."""
    a30 = a & 0x3FFFFFFF
    b30 = b & 0x3FFFFFFF
    acc = 0
    carry = 0
    for lane in range(5):
        da = (a30 >> (6 * lane)) & 0x3F
        db = (b30 >> (6 * lane)) & 0x3F
        s = da + db + carry
        acc |= (s % 48) << (6 * lane)
        carry = 1 if s >= 48 else 0
    return acc & MASK32


def _hyb_hadd(st: QISState, ins: Instruction) -> None:
    st.gpr[ins.rd] = _hyb_digit_stream(st.gpr[ins.rs1], st.gpr[ins.rs2])
    st.status = 0x90


def _hyb_hmac(st: QISState, ins: Instruction) -> None:
    st.gpr[ins.rd] = _hyb_digit_stream(st.gpr[ins.rs1], st.gpr[ins.rs2])
    st.status = 0x90


def _hyb_hmul(st: QISState, ins: Instruction) -> None:
    a = st.gpr[ins.rs1]
    b = st.gpr[ins.rs2]
    a30 = a & 0x3FFFFFFF
    b30 = b & 0x3FFFFFFF
    mant = (a & 0x3F) * (b & 0x3F)
    exp_raw = (a30 + b30) & 0x3FFFFFFF
    hi = ((exp_raw >> 12) + (mant >> 6)) & 0x3FFFF
    st.gpr[ins.rd] = ((hi << 12) | (mant & 0xFFF)) & MASK32
    st.status = 0x90


def _hyb_hpack(st: QISState, ins: Instruction) -> None:
    a = st.gpr[ins.rs1]
    e = a & 1
    t = (a >> 1) & 0x3
    m = (a >> 3) & 1
    p = (a >> 4) & 0x3
    st.gpr[ins.rd] = e + 2 * t + 6 * m + 12 * p
    st.status = 0x90


def _hyb_hunpack(st: QISState, ins: Instruction) -> None:
    d = st.gpr[ins.rs1] & 0x3F
    dm = d % 6
    e = dm % 2
    t = dm // 2
    m = (d // 6) % 2
    p = (d // 12) & 0x3
    st.gpr[ins.rd] = e | (t << 1) | (m << 3) | (p << 4)
    st.status = 0x90


def _hyb_h2log(st: QISState, ins: Instruction) -> None:
    a = st.gpr[ins.rs1] & 0x3FFFFFFF
    if a == 0:
        st.gpr[ins.rd] = 0
    else:
        e = a.bit_length() - 1                       # floor(log2(a)), a >= 1
        m = (a >> (e - 11)) & MASK12 if e >= 11 else (a << (11 - e)) & MASK12
        st.gpr[ins.rd] = ((e << 12) | m) & MASK32
    st.status = 0x90


# ---------------------------------------------------------------------------
# LSU and control flow
# ---------------------------------------------------------------------------
def _ld(st: QISState, ins: Instruction) -> None:
    idx = ((st.gpr[ins.rs1] & MASK16) + sign_extend_12(ins.imm)) & MASK12
    st.gpr[ins.rd] = st.dmem[idx]
    st.status = 0x20


def _st(st: QISState, ins: Instruction) -> None:
    idx = ((st.gpr[ins.rs1] & MASK16) + sign_extend_12(ins.imm)) & MASK12
    st.dmem[idx] = st.gpr[ins.rs2]
    st.status = 0x20


def _branch(st: QISState, ins: Instruction) -> None:
    # C40-补: 分支偏移是**字位移**。执行核在调用前把目标指令下标放进 st.branch_dst
    # (它需要程序的字布局, 而语义函数只有一条指令)。没有预解析时退回旧口径, 以便
    # 纯语义单元测试 (直接构造单条指令) 仍可运行。
    # st.branched 是"本次执行真的跳了"的**显式**信号 —— 不能用 pc 是否变化来推断:
    # 目标与当前取指 PC 恰好相等时 (跳到最后一条指令附近很常见) 那个推断会漏判,
    # 于是该冲刷的 2 条年轻指令没有冲刷。
    st.branched = True
    dst = getattr(st, "branch_dst", None)
    if dst is not None:
        st.pc = dst & MASK32
        st.branch_dst = None
        return
    st.pc = (st.pc + sign_extend_12(ins.imm)) & MASK32


def _beq(st: QISState, ins: Instruction) -> None:
    if st.gpr[ins.rs1] == st.gpr[ins.rs2]:
        _branch(st, ins)


def _bne(st: QISState, ins: Instruction) -> None:
    if st.gpr[ins.rs1] != st.gpr[ins.rs2]:
        _branch(st, ins)


def _jal(st: QISState, ins: Instruction) -> None:
    # C40-补: the link register holds the index of the instruction after the JAL.
    # The cores pre-position st.branch_link (they know the index); the fallback keeps
    # single-instruction semantics tests working.
    link = getattr(st, "branch_link", None)
    if link is not None:
        st.gpr[ins.rd] = link & MASK32
    else:
        st.gpr[ins.rd] = st.pc & MASK32
    _branch(st, ins)



def _qsyn_execute(st: QISState, ins: Instruction) -> None:
    """v4.0 QSYN 10 条确定性语义（原生轨自己的第二实现）。

    这里不接 qslc 的 Rust 参考（sim.rs 不解 0xF4），而是把 qis_pkg.vh 注释里的
    四种耦合机制落成可执行、可审计的进程内模型：qreg/xreg、π·bit 旋转角、
    EPR 句柄表、CSR 文件、委托记录。claim=model，不写 measured。
    """
    op = int(getattr(ins, "wide_subop", -1))
    rd, rs = int(ins.rd), int(ins.rs1)
    imm = int(ins.imm)
    st.status = 0xF4
    if op == 0x00:                       # QMEASZ_B: measure + xreg + branch
        bit = int(st.qreg[rs]) & 1
        st.xreg[rd] = bit
        if bit:
            st.pc = (st.pc + sign_extend_12(imm)) & MASK32
        return
    if op == 0x01:                       # QMOV_Q2X: measurement → xreg
        st.xreg[rd] = int(st.qreg[rs]) & 1
        return
    if op == 0x02:                       # QMOV_X2Q: xreg → rotation angle
        bit = int(st.xreg[rs]) & 1
        st.qreg[rd] = bit
        st.qangle[rd] = math.pi * bit
        return
    if op == 0x03:                       # QEPR_ALLOC
        st.qsyn_epr[rd] = "epr-%d-%d" % (rs, rd)
        return
    if op == 0x04:                       # QEPR_FREE
        if rs not in st.qsyn_epr:
            raise QIS2Error("QSYN QEPR_FREE: r%d 没有 EPR 句柄" % rs)
        del st.qsyn_epr[rs]
        return
    if op == 0x05:                       # QEPR_CX: consume one EPR pair
        if rs not in st.qsyn_epr:
            raise QIS2Error("QSYN QEPR_CX: r%d 没有 EPR 句柄" % rs)
        del st.qsyn_epr[rs]
        return
    if op == 0x06:                       # QCSR_RD
        st.xreg[rd] = int(st.csr.get(imm & 0xFFFF, 0))
        return
    if op == 0x07:                       # QCSR_WR
        st.csr[imm & 0xFFFF] = int(st.xreg[rs])
        return
    if op == 0x08:                       # QDELEG
        st.qsyn_delegated[rd] = imm
        return
    if op == 0x09:                       # QRECV
        if rs not in st.qsyn_delegated:
            raise QIS2Error("QSYN QRECV: xreg=%d 没有委托记录" % rs)
        del st.qsyn_delegated[rs]
        return
    raise QIS2Error("QSYN unknown qsyn_op 0x%02X" % op)


# ---------------------------------------------------------------------------
# opcode -> (mnemonic, semantics)
# ---------------------------------------------------------------------------
SEMANTICS: Dict[int, Tuple[str, object]] = {
    0x00: ("qq",   lambda st, i: _set(st, i.rd, st.gpr[i.rs1], 0x80)),
    0x04: ("qft",  lambda st, i: _set(st, i.rd, st.gpr[i.rs1] * ((i.imm % 8) + 1), 0x80)),
    0x08: ("qwt",  lambda st, i: _set(st, i.rd, st.gpr[i.rs1] * qwt_factor(i.imm), 0x80)),
    0x0C: ("qent", lambda st, i: _set(st, i.rd, st.gpr[i.rs1] * st.gpr[i.rs2], 0x80)),
    0x10: ("wconv", _wconv),
    0x14: ("watt",  _watt),
    0x18: ("wpool", _wpool),
    0x1C: ("wnorm", _wnorm),
    0x20: ("msp",  lambda st, i: _set(st, i.rd, st.gpr[i.rs1] + i.imm, 0x30)),
    0x24: ("mrt",  lambda st, i: _set(st, i.rd,
                                       ((st.gpr[i.rs1] % 8) << 8) | (i.imm & 0xFF), 0x30)),
    0x28: ("mac",  _mac),
    0x2C: ("mma",  _mma),
    0x30: ("ttc",  lambda st, i: _set(st, i.rd, st.entropy_s * i.imm, 0x40)),
    0x34: ("ttm",  lambda st, i: _set(st, i.rd, st.gpr[i.rs1] * (st.entropy_t + 1), 0x40)),
    0x38: ("ttq",  lambda st, i: _set(st, i.rd, st.gpr[i.rs1] * ((256 - st.entropy_m) & MASK32), 0x40)),
    0x40: ("pop_poe", lambda st, i: _set(st, i.rd, st.gpr[i.rs1] + i.imm, 0xA0)),
    0x44: ("pop_ptr", lambda st, i: _set(st, i.rd, st.gpr[i.rs1] >> (i.imm % 32), 0xA0)),
    0x48: ("pop_pqc", lambda st, i: _set(st, i.rd, st.gpr[i.rs1] * (st.entropy_s + 1), 0xA0)),
    0x50: ("emq_rabi", lambda st, i: _set(st, i.rd,
                                          st.gpr[i.rs1] * i.imm + st.entropy_s, 0x60)),
    0x54: ("emq_cpmg", lambda st, i: _set(st, i.rd, (~st.gpr[i.rs1]) + 1, 0x60)),
    0x60: ("beq", _beq),
    0x64: ("bne", _bne),
    0x68: ("jmp", _branch),
    0x6C: ("jal", _jal),
    0x70: ("ld", _ld),
    0x74: ("st", _st),
    0x90: ("pass", lambda st, i: _set(st, i.rd, st.gpr[i.rs1], 0x20)),
    0x94: ("add",  lambda st, i: _set(st, i.rd, st.gpr[i.rs1] + st.gpr[i.rs2], 0x20)),
    0x98: ("mul",  lambda st, i: _set(st, i.rd, st.gpr[i.rs1] * st.gpr[i.rs2], 0x20)),
    0x9C: ("max",  lambda st, i: _set(st, i.rd, max(st.gpr[i.rs1], st.gpr[i.rs2]), 0x20)),
    0x92: ("hyb_h2log", _hyb_h2log),
    0x95: ("hyb_hadd", _hyb_hadd),
    0x99: ("hyb_hmul", _hyb_hmul),
    0x9D: ("hyb_hmac", _hyb_hmac),
    0x9E: ("hyb_hpack", _hyb_hpack),
    0x9F: ("hyb_hunpack", _hyb_hunpack),
    0xA0: ("sec_hmac", lambda st, i: _set(st, i.rd, st.gpr[i.rs2] * 0x9E3779B9, 0xB0)),
    0xA4: ("sec_intent", lambda st, i: _set(st, i.rd, 1 if (st.gpr[i.rs2] & 0xF) != 0 else 0, 0xB0)),
    0xA8: ("sec_filter", _sec_filter),
    0xB0: ("pqc_kem", _pqc_kem),
    0xB4: ("pqc_sign", _pqc_sign),
    0xB8: ("qkd_detect", lambda st, i: _set(st, i.rd, 10 if st.gpr[i.rs1] >= 11 else 285, 0xB0)),
    0xF0: ("barrier", _barrier),
    0xF1: ("nop", lambda st, i: None),
    0xFF: ("hlt", lambda st, i: None),
}
# ---------------------------------------------------------------------------
# v3.5 QOP extension family: qload/qfft/qifft/qsin/qcos/qexp/qenergy/qphase/qrd/qrn
# ---------------------------------------------------------------------------
# These ten opcodes used to be registered as `_noop` under the comment "the Rust reference
# explicitly no-ops them (see the sim.rs execute arm)", and SKIPPED claimed in addition that
# "the reference decoder also rejects these opcodes (unknown opcode)".  BOTH CLAIMS WERE
# FALSE.  qslc/src/sim.rs implements all ten -- QFFT/QIFFT at :1055-1108, QSIN/QCOS at
# :1109-1118, QEXP at :1119-1126, QPHASE at :1127-1134, QRD at :1136-1146, QRN at :1046-1053
# and QENERGY at :1040-1045 -- and qis_rtl/qis_pkg.vh v3.4 allocates 0x01-0x0D with
# qis_rtl/qis_decoder.v covering every one of them.  The stubs were therefore not a semantic
# disagreement but a missing implementation resting on a wrong premise, and they are the whole
# of this model's divergence: 410 of the 1143 executed instructions, while the WOP family it
# does implement agrees 585/585.
#
# The readings implemented here are the ADJUDICATED ones: what the module banner
# qis_rtl/qis_qext2.v:1-8 requires, and what qis_rtl_v35/qis_qext2.v now realises.  The three
# ops whose as-coded v3.4 hardware contradicted that banner are marked below; the clause
# citations are in qis_rtl_v35/README.md.  Nothing here is a transcription of another model:
# the formulas are re-derived with explicit masking, and where they agree with sim.rs they
# agree because both implement the same adjudicated reading.
_QOP_TW_C = (16384, 11585, 0, -11585, -16384, -11585, 0, 11585)
_QOP_TW_S = (0, -11585, -16384, -11585, 0, 11585, 16384, 11585)
_QOP_SIN = (0, 11585, 16384, 11585, 0, -11585, -16384, -11585)
_QOP_COS = (16384, 11585, 0, -11585, -16384, -11585, 0, 11585)
_QOP_EXP = (16384, 14427, 12700, 11180, 9843, 8666, 7629, 6716)


def _s16(v: int) -> int:
    """Reinterpret a 16-bit container as the signed Q1.14 value it holds."""
    v &= 0xFFFF
    return v - 0x10000 if v >= 0x8000 else v


def _octant(sr: int, si: int) -> int:
    """The octant map of qis_qext2.v:122-125, evaluated on a signed (sr, si)."""
    if sr >= 0 and si >= 0:
        return 0 if sr >= si else 1
    if sr < 0 and si >= 0:
        return 2 if si >= -sr else 3
    if sr < 0 and si < 0:
        return 4 if -sr >= -si else 5
    return 6 if -si >= sr else 7


def _tw(m: int) -> Tuple[int, int]:
    """The RTL's rotation constants (qis_qext2.v:32-43): 4'd0..4'd7, default (16384, 0).

    The case arms cover three bits while the call site passes a four-bit index, so every
    m in 8..15 falls through to `default` and carries no rotation.
    """
    m &= 15
    return (_QOP_TW_C[m], _QOP_TW_S[m]) if m < 8 else (16384, 0)


def _qload(st: QISState, ins: Instruction) -> None:
    """QLOAD 0x01 -- scalar broadcast into all 16 re lanes, im cleared (qis_qext.v:40-44)."""
    scalar = st.gpr[ins.rs1] & 0xFFFF
    st.psi_re[:] = [scalar] * 16
    st.psi_im[:] = [0] * 16
    st.status = 0x30


def _qfft_common(st: QISState, inv: bool) -> None:
    out_re, out_im = [], []
    for k in range(16):
        sr = si = 0
        for n in range(16):
            re = _s16(st.psi_re[n])
            im = _s16(st.psi_im[n])
            c, sn = _tw(k * n)
            if inv:
                sn = -sn
            sr += re * c - im * sn
            si += re * sn + im * c
        sh = 18 if inv else 14
        out_re.append((sr >> sh) & 0xFFFF)
        out_im.append((si >> sh) & 0xFFFF)
    st.psi_re[:] = out_re
    st.psi_im[:] = out_im
    st.status = 0x30


def _qfft(st: QISState, ins: Instruction) -> None:
    """QFFT 0x02 -- qis_qext2.v:60-74; sr[29:14] is a full 16-bit slice, so the lane fills."""
    _qfft_common(st, False)


def _qifft(st: QISState, ins: Instruction) -> None:
    """QIFFT 0x03 -- ADJUDICATED: the output lane is a full 16-bit Q1.14 container.

    v3.4 selected `sr[29:18]`, a 12-bit part-select which IEEE 1800-2017 section 11.8.2
    makes unsigned: the lane was zero-extended into [0, 4095] and no negative result was
    representable.  The >>18 is KEPT -- qis_qext2.v:75 states the arm as conjugate twiddle
    plus a 1/16 scale, which the extra four bits relative to QFFT's >>14 are exactly -- and
    only the slice widens, to sr[33:18].  `(sr >> 18) & 0xFFFF` is that same 16-bit slice.
    """
    _qfft_common(st, True)


def _qbucket_lut(st: QISState, lut: Tuple[int, ...]) -> None:
    """QSIN/QCOS/QEXP share the 3-bit bucket index at qis_qext2.v:93/:100/:107."""
    for i in range(16):
        st.psi_re[i] = lut[(st.psi_re[i] >> 13) & 0x7] & 0xFFFF
        st.psi_im[i] = 0
    st.status = 0x30


def _qsin(st: QISState, ins: Instruction) -> None:
    _qbucket_lut(st, _QOP_SIN)


def _qcos(st: QISState, ins: Instruction) -> None:
    _qbucket_lut(st, _QOP_COS)


def _qexp(st: QISState, ins: Instruction) -> None:
    _qbucket_lut(st, _QOP_EXP)


def _qenergy(st: QISState, ins: Instruction) -> None:
    """QENERGY 0x09 -- field energy into the GPR: sum(re^2 + im^2), 32-bit, wraps.

    The squares are taken on the raw unsigned containers, which is what qis_qext.v:23-30
    does; squaring makes the reinterpretation irrelevant, so this op is unaffected by the
    v3.4/v3.5 sign question.
    """
    e = 0
    for i in range(16):
        re = st.psi_re[i] & 0xFFFF
        im = st.psi_im[i] & 0xFFFF
        e = (e + re * re + im * im) & MASK32
    st.gpr[ins.rd] = e
    st.status = 0x30


def _qphase(st: QISState, ins: Instruction) -> None:
    """QPHASE 0x0A -- ADJUDICATED: signed Q1.14 lanes, summed over the whole 16-lane field.

    v3.4 wrote `$signed({16'd0, lane})`, whose bit 31 is a literal 0, so no sign extension
    happened: both sums were confined to [0, 4*65535], the guards at :122 were always true
    and the branches at :123-:125 were dead code, leaving 6 of the 8 declared octants
    unreachable.  qis_qext2.v:2 declares the lanes Q1.14 -- which is how the sibling read
    at :65 takes them -- and qis_qext2.v:7 calls the operator the octant code of the FIELD
    vector sum.
    """
    sr = sum(_s16(x) for x in st.psi_re)
    si = sum(_s16(x) for x in st.psi_im)
    st.gpr[ins.rd] = _octant(sr, si)
    st.status = 0x30


def _qrd(st: QISState, ins: Instruction) -> None:
    """QRD 0x0B -- ADJUDICATED: the metric |re|+|im| is not truncated to 16 bits.

    qis_qext2.v:8 states "keep the lane with the largest |re|+|im|".  v3.4 accumulated into
    a 16-bit register and the largest metric the field can express is 32768+32768 = 65536,
    which wraps to 0 and is then never selected by the strict `>`: the lane holding the true
    maximum was dropped in favour of a smaller one.  The tie rule is the hardware's -- best
    starts at 0 with a strict comparison -- so an all-zero field keeps lane 0.
    """
    best, bestv = 0, 0
    for i in range(16):
        v = abs(_s16(st.psi_re[i])) + abs(_s16(st.psi_im[i]))
        if v > bestv:
            bestv, best = v, i
    bre, bim = st.psi_re[best], st.psi_im[best]
    st.psi_re[:] = [0] * 16
    st.psi_im[:] = [0] * 16
    st.psi_re[best] = bre
    st.psi_im[best] = bim
    st.status = 0x30


def _qrn(st: QISState, ins: Instruction) -> None:
    """QRN 0x0D -- per-lane unsigned division by rate = imm[7:0] (0 -> 1); qis_qext.v:48-53."""
    rate = ins.imm & 0xFF
    if rate == 0:
        rate = 1
    for i in range(16):
        st.psi_re[i] = ((st.psi_re[i] & 0xFFFF) // rate) & 0xFFFF
        st.psi_im[i] = ((st.psi_im[i] & 0xFFFF) // rate) & 0xFFFF
    st.status = 0x30


SEMANTICS.update({
    # v3.5 QOP extension family -- now genuinely implemented.  The previous `_noop`
    # registrations rested on a false claim about qslc/src/sim.rs; see the block above.
    0x01: ("qload", _qload), 0x02: ("qfft", _qfft), 0x03: ("qifft", _qifft),
    0x05: ("qsin", _qsin), 0x06: ("qcos", _qcos), 0x07: ("qexp", _qexp),
    0x09: ("qenergy", _qenergy), 0x0A: ("qphase", _qphase),
    0x0B: ("qrd", _qrd), 0x0D: ("qrn", _qrn),
    # WOPX / EWOP：按 RTL 波场单元公式实现（与 sim.rs exec_* 一致）。
    0xC0: ("wconv2d", _wconv2d), 0xC1: ("wpool2d", _wpool2d),
    0xC2: ("wnorm2d", _wnorm2d), 0xC3: ("wmix", _noop),
    0xD0: ("ewadd", _ewadd), 0xD1: ("ewmul", _ewmul), 0xD2: ("ewsum", _ewsum),
    # MOPX / SYS 扩展：Rust 参考为显式 no-op；不是静默丢失，而是目标语义。
    0xE0: ("mqx", _noop), 0xE1: ("mmv", _noop),
    0xE2: ("mcl", _noop), 0xE3: ("mtr", _noop),
    0xF2: ("nuke", _noop), 0xF3: ("dump", _noop),
    0xF5: ("assert", _noop), 0xF6: ("verify", _noop),
    # QSYN 不走 qslc 参考解码；由 VQPU/QISV 原生轨自己的语义/运行时承担。
    0x8F: ("lli", lambda st, i: _set(st, i.rd, i.imm, 0x40)),
    0xF4: ("qsyn", _qsyn_execute),
})



def execute_instruction(st: QISState, ins: Instruction) -> bool:
    """Apply one decoded instruction.  Returns True if the instruction is a HLT."""
    # E7: **only the WIDE form of TTC** leaves the pure-compute domain and runs a
    # coupling event, with amount = (imm & 0xFF) + 1.  The budget is a hard constraint:
    # when the event is refused the instruction is NOT executed, the status becomes
    # 0xE7 and the core stops (mirrors sim.rs:772-780).
    if ins.opcode == 0x30 and getattr(ins, "wide_subop", None) == 3:
        if st.domain.coupling_event((int(ins.imm) & 0xFF) + 1) is not None:
            st.status = STATUS_BUDGET_EXHAUSTED
            return True
    entry = SEMANTICS.get(ins.opcode)
    if entry is None:
        raise QIS2Error("no semantics implemented for opcode 0x%02X" % ins.opcode)
    entry[1](st, ins)
    return ins.opcode == 0xFF


# ---------------------------------------------------------------------------
# coverage table (honest reporting: what is implemented, what is not)
# ---------------------------------------------------------------------------
# status: "implemented" | "skipped"
# source: "spec"        - the semantic column of QIS_ISA_SPEC.md is sufficient
#         "spec+sim.rs" - the spec only gives a gloss; the exact formula was read
#                         from qslc/src/sim.rs and then re-implemented here
_IMPL_ROWS = [
    ("qq", "0x00", "QOP", "spec"), ("qft", "0x04", "QOP", "spec"),
    ("qwt", "0x08", "QOP", "spec"), ("qent", "0x0C", "QOP", "spec"),
    ("wconv", "0x10", "WOP", "spec+sim.rs"), ("watt", "0x14", "WOP", "spec+sim.rs"),
    ("wpool", "0x18", "WOP", "spec+sim.rs"), ("wnorm", "0x1C", "WOP", "spec+sim.rs"),
    ("msp", "0x20", "MOP", "spec"), ("mrt", "0x24", "MOP", "spec+sim.rs"),
    ("mac", "0x28", "MOP", "spec"), ("mma", "0x2C", "MOP", "spec"),
    ("ttc", "0x30", "TOP", "spec"), ("ttm", "0x34", "TOP", "spec"), ("ttq", "0x38", "TOP", "spec"),
    ("pop_poe", "0x40", "POP", "spec"), ("pop_ptr", "0x44", "POP", "spec"),
    ("pop_pqc", "0x48", "POP", "spec"),
    ("emq_rabi", "0x50", "EMQ", "spec"), ("emq_cpmg", "0x54", "EMQ", "spec"),
    ("beq", "0x60", "BRH", "spec+sim.rs"), ("bne", "0x64", "BRH", "spec+sim.rs"),
    ("jmp", "0x68", "BRH", "spec+sim.rs"), ("jal", "0x6C", "BRH", "spec+sim.rs"),
    ("ld", "0x70", "LSU", "spec+sim.rs"), ("st", "0x74", "LSU", "spec+sim.rs"),
    ("pass", "0x90", "SCALAR", "spec"), ("add", "0x94", "SCALAR", "spec"),
    ("mul", "0x98", "SCALAR", "spec"), ("max", "0x9C", "SCALAR", "spec"),
    ("hyb_h2log", "0x92", "HYBRID", "spec+sim.rs"), ("hyb_hadd", "0x95", "HYBRID", "spec+sim.rs"),
    ("hyb_hmul", "0x99", "HYBRID", "spec+sim.rs"), ("hyb_hmac", "0x9D", "HYBRID", "spec+sim.rs"),
    ("hyb_hpack", "0x9E", "HYBRID", "spec+sim.rs"), ("hyb_hunpack", "0x9F", "HYBRID", "spec+sim.rs"),
    ("sec_hmac", "0xA0", "SEC", "spec+sim.rs"), ("sec_intent", "0xA4", "SEC", "spec+sim.rs"),
    ("sec_filter", "0xA8", "SEC", "spec+sim.rs"), ("pqc_kem", "0xB0", "SEC", "spec+sim.rs"),
    ("pqc_sign", "0xB4", "SEC", "spec+sim.rs"), ("qkd_detect", "0xB8", "SEC", "spec+sim.rs"),
    ("barrier", "0xF0", "SYS", "spec"), ("nop", "0xF1", "SYS", "spec"), ("hlt", "0xFF", "SYS", "spec"),
    # wide immediate encodings (control words 0x80 / 0x81) - not part of the 45
    ("wide_msp", "0x80/0", "MOP", "spec+sim.rs"), ("wide_qft", "0x80/1", "QOP", "spec"),
    ("wide_qwt", "0x80/2", "QOP", "spec"), ("wide_ttc", "0x80/3", "TOP", "spec"),
    ("wide_emq_rabi", "0x80/4", "EMQ", "spec"), ("wide_watt", "0x80/5", "WOP", "spec+sim.rs"),
    ("wide_add2", "0x80/6", "MOP", "spec+sim.rs"), ("wide_0x81", "0x81", "-", "spec+sim.rs"),
    # v3.4 PAGE0 完整化: QOP ext / WOPX / EWOP / MOPX / SYS ext（72 条）
    ("qload", "0x01", "QOP", "spec+sim.rs"), ("qfft", "0x02", "QOP", "spec+sim.rs"),
    ("qifft", "0x03", "QOP", "spec+sim.rs"), ("qsin", "0x05", "QOP", "spec+sim.rs"),
    ("qcos", "0x06", "QOP", "spec+sim.rs"), ("qexp", "0x07", "QOP", "spec+sim.rs"),
    ("qenergy", "0x09", "QOP", "spec+sim.rs"), ("qphase", "0x0A", "QOP", "spec+sim.rs"),
    ("qrd", "0x0B", "QOP", "spec+sim.rs"), ("qrn", "0x0D", "QOP", "spec+sim.rs"),
    ("wconv2d", "0xC0", "WOPX", "spec+sim.rs"), ("wpool2d", "0xC1", "WOPX", "spec+sim.rs"),
    ("wnorm2d", "0xC2", "WOPX", "spec+sim.rs"), ("wmix", "0xC3", "WOPX", "spec+sim.rs"),
    ("ewadd", "0xD0", "EWOP", "spec+sim.rs"), ("ewmul", "0xD1", "EWOP", "spec+sim.rs"),
    ("ewsum", "0xD2", "EWOP", "spec+sim.rs"),
    ("mqx", "0xE0", "MOPX", "spec+sim.rs"), ("mmv", "0xE1", "MOPX", "spec+sim.rs"),
    ("mcl", "0xE2", "MOPX", "spec+sim.rs"), ("mtr", "0xE3", "MOPX", "spec+sim.rs"),
    ("nuke", "0xF2", "SYS", "spec+sim.rs"), ("dump", "0xF3", "SYS", "spec+sim.rs"),
    ("assert", "0xF5", "SYS", "spec+sim.rs"), ("verify", "0xF6", "SYS", "spec+sim.rs"),
    ("wide_lli", "0x80/7", "GWIDE", "spec+sim.rs"),
    # v4.0 QSYN 10 条：解码 + 原生轨确定性语义（qis_pkg.vh 注释 + VQPU runtime）。
    ("qsyn_qmeasz_b", "0xF4/0", "QSYN", "native-model"),
    ("qsyn_qmov_q2x", "0xF4/1", "QSYN", "native-model"),
    ("qsyn_qmov_x2q", "0xF4/2", "QSYN", "native-model"),
    ("qsyn_qepr_alloc", "0xF4/3", "QSYN", "native-model"),
    ("qsyn_qepr_free", "0xF4/4", "QSYN", "native-model"),
    ("qsyn_qepr_cx", "0xF4/5", "QSYN", "native-model"),
    ("qsyn_qcsr_rd", "0xF4/6", "QSYN", "native-model"),
    ("qsyn_qcsr_wr", "0xF4/7", "QSYN", "native-model"),
    ("qsyn_qdeleg", "0xF4/8", "QSYN", "native-model"),
    ("qsyn_qrecv", "0xF4/9", "QSYN", "native-model"),

]

IMPLEMENTATION: Dict[str, Dict[str, str]] = {
    name: {"opcode": op, "family": fam, "status": "implemented", "source": src}
    for (name, op, fam, src) in _IMPL_ROWS
}
SKIPPED: Dict[str, Dict[str, str]] = {}
# Two claims used to stand here and both were false, so they are recorded rather than
# quietly deleted:
#   1. "no encoding in the 45-instruction SSOT; the reference decoder also rejects these
#      opcodes (unknown opcode)".  qis_rtl/qis_pkg.vh v3.4 allocates 0x01-0x0D and
#      qis_rtl/qis_decoder.v covers every one of the 73 OP_* macros; the 45-instruction
#      figure is the v3.3 *documentation* surface, not the encoding surface.  The canonical
#      counts are derived in infra/ssot_check.py:derive_isa_counts() (82 instructions /
#      18 families).
#   2. the `_noop` registrations for the QOP extension family, which claimed the Rust
#      reference no-ops them.  See the v3.5 block above SEMANTICS.update.
# Nothing is skipped any more: every opcode this model's coverage table claims as
# "implemented" now has real semantics behind it.  The QSYN page is owned by the native
# VQPU track (nostos/vqpu/qsyn.py) and is reached here through 0xF4, not skipped.

for _op, _name in {
        0x00: "QMEASZ_B", 0x01: "QMOV_Q2X", 0x02: "QMOV_X2Q",
        0x03: "QEPR_ALLOC", 0x04: "QEPR_FREE", 0x05: "QEPR_CX",
        0x06: "QCSR_RD", 0x07: "QCSR_WR", 0x08: "QDELEG", 0x09: "QRECV",
}.items():
    _qsyn_row_unused = {
        "opcode": "0xF4/%d" % _op, "family": "QSYN", "status": "skipped",
        "source": "v4.0 QSYN native VQPU page; qslc reference simulator rejects "
                  "0xF4, so this entry is decode+explicit-unsupported rather than "
                  "a fabricated Rust crosscheck.",
    }



def implemented() -> List[str]:
    return sorted(IMPLEMENTATION)


def skipped() -> List[str]:
    return sorted(SKIPPED)


# ---------------------------------------------------------------------------
# execution cores
# ---------------------------------------------------------------------------
PIPELINE_NAMES = ["IDLE", "BARRIER", "COMPUTE", "TUNNEL", "SCHED", "WBACK"]


class CoreBase:
    def __init__(self, insts: List[Instruction], state: Optional[QISState] = None) -> None:
        self.insts = insts
        self.st = state if state is not None else QISState()
        self.halted = False
        self.cycle = 0
        self.retired = 0
        self.stall_cycles = 0
        # C40-补: 字地址 -> 指令下标 (qis2.Instruction.addr 是真实字偏移, 变长指令会跳号)。
        self.idx_of_word = {ins.addr: i for i, ins in enumerate(insts)}
        self.n_words = (insts[-1].addr + insts[-1].n_words) if insts else 0

    def branch_dst(self, idx: int, imm: int) -> Optional[int]:
        """字位移 -> 目标指令下标。None = 落在一条变长指令的载荷字中间 (编码错误)。"""
        tw = self.insts[idx].addr + 1 + sign_extend_12(imm)
        if tw in self.idx_of_word:
            return self.idx_of_word[tw]
        if tw >= self.n_words:
            return len(self.insts)          # 程序结束: 取指自然停止
        return None

    def commit_status(self, opcode: int) -> None:
        """The reference commits 0xFF for every instruction except HLT/NOP/BARRIER."""
        # E7 is a hard stop: a refused coupling event sets 0xE7 *before* the instruction
        # commits, and committing must not overwrite it (sim.rs sets it and returns).
        if self.st.status == STATUS_BUDGET_EXHAUSTED:
            return
        if opcode not in (0xFF, 0xF1, 0xF0):
            self.st.status = 0xFF

    def snapshot(self, dmem_lo: int = 0, dmem_hi: int = -1) -> Dict[str, object]:
        return self.st.snapshot(dmem_lo, dmem_hi, self.pipeline_stage())

    def pipeline_stage(self) -> int:
        return 0


class SequentialCore(CoreBase):
    """Literal spec reading: one instruction per step, PC = next instruction."""

    def step(self) -> bool:
        if self.halted or self.st.pc >= len(self.insts):
            return False
        self.cycle += 1
        idx = self.st.pc
        ins = self.insts[idx]
        self.st.pc = (self.st.pc + 1) & MASK32
        # C40-补: 分支目标按字位移预解析后交给语义函数。
        self.st.branched = False
        if ins.opcode in (0x60, 0x64, 0x68, 0x6C):
            self.st.branch_dst = self.branch_dst(idx, ins.imm)
            self.st.branch_link = idx + 1
        is_hlt = execute_instruction(self.st, ins)
        self.st.branch_dst = None
        self.st.branch_link = None
        self.commit_status(ins.opcode)
        self.retired += 1
        if is_hlt:
            self.halted = True
        return True

    def run(self, max_cycles: int = 10000) -> int:
        for _ in range(max_cycles):
            if not self.step():
                return self.cycle
        return self.cycle


class PipelinedCore(CoreBase):
    """Cycle-accurate mirror of the reference 5-stage in-order pipeline.

    FETCH -> DECODE -> EXECUTE -> WB, one instruction advances per cycle.
    Control flow resolves in EXECUTE, where the PC has already been advanced by
    the two following fetches - which is what makes the effective branch offset
    differ from a sequential reading of the spec.
    """

    def __init__(self, insts, state=None) -> None:
        super().__init__(insts, state)
        self.fetch: Optional[Instruction] = None
        self.decode: Optional[Instruction] = None
        self.execute: Optional[Instruction] = None
        self.wb: Optional[Instruction] = None
        # C40: the branch base is index(branch) + 1, so the index of the instruction in
        # each stage is carried alongside it (this pipeline is one stage deeper than the
        # Rust reference's, so `pc - k` is not a portable way to recover the index).
        self.fetch_idx: Optional[int] = None
        self.decode_idx: Optional[int] = None
        self.execute_idx: Optional[int] = None
        self.stage = 0

    def pipeline_stage(self) -> int:
        return self.stage

    def step(self) -> bool:
        if self.halted and self.wb is None:
            return False
        self.cycle += 1
        if self.wb is not None:                      # WRITE-BACK
            ins, self.wb = self.wb, None
            self.commit_status(ins.opcode)
            self.retired += 1
        if self.execute is not None:                 # EXECUTE
            ins, self.execute = self.execute, None
            exec_idx, self.execute_idx = self.execute_idx, None
            is_branch = ins.opcode in (0x60, 0x64, 0x68, 0x6C)
            # -- C40-补: branch target is a WORD displacement --
            #    target_word = word_addr(branch) + 1 + sign_extend(imm)
            #    qis_rtl/qis_pipeline.v:300-302 (if_pc_reg steps by words) and
            #    qslc/src/sim.rs::resolve_branch are the same convention.  The target is
            #    resolved here (this class knows the program's word layout) and handed to
            #    the shared semantics function through st.branch_dst.
            saved_pc = self.st.pc
            self.st.branched = False
            if is_branch and exec_idx is not None:
                self.st.branch_dst = self.branch_dst(exec_idx, ins.imm)
                self.st.branch_link = exec_idx + 1
            if execute_instruction(self.st, ins):
                self.halted = True
            if is_branch:
                taken = bool(self.st.branched)
                self.st.branch_dst = None
                self.st.branch_link = None
                if not taken:
                    self.st.pc = saved_pc       # not taken: fetch PC continues sequentially
                else:
                    # Flush the two younger stages -- same as sim.rs and the RTL's
                    # branch_flush (qis_pipeline.v:917).  Kept so that the two cores in
                    # this file differ only in cycle accounting, never in architectural state.
                    self.decode = None
                    self.fetch = None
                    self.decode_idx = None
                    self.fetch_idx = None
                    self.stall_cycles += 2
            self.wb = ins
        if self.decode is not None:                  # DECODE
            self.execute, self.decode = self.decode, None
            self.execute_idx, self.decode_idx = self.decode_idx, None
        if self.fetch is not None:                   # FETCH -> DECODE
            self.decode, self.fetch = self.fetch, None
            self.decode_idx, self.fetch_idx = self.fetch_idx, None
        if not self.halted and self.st.pc < len(self.insts):
            self.fetch = self.insts[self.st.pc]
            self.fetch_idx = self.st.pc
            self.st.pc = (self.st.pc + 1) & MASK32
        self.stage = (1 if self.fetch is not None else
                      2 if self.decode is not None else
                      3 if self.execute is not None else
                      4 if self.wb is not None else 0)
        empty = (self.fetch is None and self.decode is None
                 and self.execute is None and self.wb is None)
        return not (empty and self.st.pc >= len(self.insts))

    def run(self, max_cycles: int = 10000) -> int:
        for _ in range(max_cycles):
            if not self.step():
                return self.cycle
        return self.cycle


def run_file(path: str, model: str = "pipelined", max_cycles: int = 10000,
             psi_seed: Optional[str] = None):
    img = qis2_load(path)
    st = QISState()
    if psi_seed:
        st.seed_psi(psi_seed)
    core = (PipelinedCore(img.instructions, st) if model == "pipelined"
            else SequentialCore(img.instructions, st))
    core.run(max_cycles)
    return core, img


if __name__ == "__main__":
    import sys
    for path in sys.argv[1:]:
        core, img = run_file(path)
        st = core.st
        print("%s: %d insts, %d cycles, pc=0x%X status=0x%02X" % (
            path, len(img.instructions), core.cycle, st.pc, st.status))
        print("  gpr=" + " ".join("%08X" % v for v in st.gpr))
        print("  psi_re=" + " ".join("%04X" % v for v in st.psi_re))
