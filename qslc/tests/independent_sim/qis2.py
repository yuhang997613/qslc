#!/usr/bin/env python3
"""qis2.py - independent implementation of the QIS2 container loader + decoder.

Written from (a) docs/QIS_ISA_SPEC.md sections 1.2/1.3/2/5 and (b) black-box
inspection of the .qis2 artefacts produced by target/release/qslc.exe.
The places where the spec was ambiguous or silent and where the reference
Rust source (qslc/src/sim.rs) had to be consulted are marked "[CONSULT]"
and are listed in README.md.

Container layout (spec section 5, "format A"):

    offset  size  field
    0       4     magic  b"QIS2"
    4       2     version  u16 LE      (0x0200 legacy, 0x0300 = mandatory checksum)
    6       4     n_words  u32 LE      (total instruction words, wide payloads included)
    10      8     entry    u64 LE      (ignored by the reference simulator)
    18      ...   n_words x u32 LE instruction stream
    ...           symbol table / debug offset / checksum trailer

Word encoding (spec section 1.2) - fixed 4 bytes:

    31..20 imm12 | 19..16 rs2 | 15..12 rs1 | 11..8 rd | 7..0 opcode

Wide immediate forms (spec 1.2 + [CONSULT] sim.rs::load_qis_binary):
    0x80 control word + 1 (or, subop 6, 2) payload words -> imm = payload word(s)
    0x81 control word + K payload words, K = control[31:28]  (1..15), imm = sum mod 2^32
    In both forms bits 19..16 of the control word are the *subop*, not rs2.
"""

from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

MAGIC = b"QIS2"
HEADER_LEN = 18                     # 4 + 2 + 4 + 8
CHECKSUM_MIN_VERSION = 0x0300       # >= this version carries a mandatory checksum
WIDE_CTRL_80 = 0x80                 # 2-word wide control word
WIDE_CTRL_81 = 0x81                 # length-declaring wide control word [CONSULT]

# ---------------------------------------------------------------------------
# Opcode table - transcribed from docs/QIS_ISA_SPEC.md section 2 (45 instructions,
# 12 families).  name -> (opcode, family).
# ---------------------------------------------------------------------------
OPCODE_TABLE: Dict[str, Tuple[int, str]] = {
    # QOP - quantum quad ops
    "qq": (0x00, "QOP"), "qft": (0x04, "QOP"), "qwt": (0x08, "QOP"), "qent": (0x0C, "QOP"),
    # WOP - wave operators (16-lane PSI)
    "wconv": (0x10, "WOP"), "watt": (0x14, "WOP"), "wpool": (0x18, "WOP"), "wnorm": (0x1C, "WOP"),
    # MOP - matrix / MoE
    "msp": (0x20, "MOP"), "mrt": (0x24, "MOP"), "mac": (0x28, "MOP"), "mma": (0x2C, "MOP"),
    # TOP - tunnelling
    "ttc": (0x30, "TOP"), "ttm": (0x34, "TOP"), "ttq": (0x38, "TOP"),
    # POP - photonic
    "pop_poe": (0x40, "POP"), "pop_ptr": (0x44, "POP"), "pop_pqc": (0x48, "POP"),
    # EMQ - electro-magnetic quantum
    "emq_rabi": (0x50, "EMQ"), "emq_cpmg": (0x54, "EMQ"),
    # BRH - branch / jump
    "beq": (0x60, "BRH"), "bne": (0x64, "BRH"), "jmp": (0x68, "BRH"), "jal": (0x6C, "BRH"),
    # LSU - load / store
    "ld": (0x70, "LSU"), "st": (0x74, "LSU"),
    # SCALAR ALU
    "pass": (0x90, "SCALAR"), "add": (0x94, "SCALAR"), "mul": (0x98, "SCALAR"), "max": (0x9C, "SCALAR"),
    # HYBRID mixed radix (shares the 0x9x high nibble with SCALAR)
    "hyb_h2log": (0x92, "HYBRID"), "hyb_hadd": (0x95, "HYBRID"), "hyb_hmul": (0x99, "HYBRID"),
    "hyb_hmac": (0x9D, "HYBRID"), "hyb_hpack": (0x9E, "HYBRID"), "hyb_hunpack": (0x9F, "HYBRID"),
    # SEC - security
    "sec_hmac": (0xA0, "SEC"), "sec_intent": (0xA4, "SEC"), "sec_filter": (0xA8, "SEC"),
    "pqc_kem": (0xB0, "SEC"), "pqc_sign": (0xB4, "SEC"), "qkd_detect": (0xB8, "SEC"),
    # SYS - system
    "barrier": (0xF0, "SYS"), "nop": (0xF1, "SYS"), "hlt": (0xFF, "SYS"),
}
# ── v3.4 PAGE0 完整 72 条：在 45 条基础表上补齐 25 条 + 两条 GOLDEN WIDE 控制字。
# 码位/族名逐条来自 qis_rtl/qis_pkg.vh（Q5 要求活读 SSOT，不手抄另一套编号）。
OPCODE_TABLE.update({
    # QOP 完整 nibble 的其余 10 条
    "qload": (0x01, "QOP"), "qfft": (0x02, "QOP"), "qifft": (0x03, "QOP"),
    "qsin": (0x05, "QOP"), "qcos": (0x06, "QOP"), "qexp": (0x07, "QOP"),
    "qenergy": (0x09, "QOP"), "qphase": (0x0A, "QOP"),
    "qrd": (0x0B, "QOP"), "qrn": (0x0D, "QOP"),
    # WOPX / EWOP / MOPX
    "wconv2d": (0xC0, "WOPX"), "wpool2d": (0xC1, "WOPX"),
    "wnorm2d": (0xC2, "WOPX"), "wmix": (0xC3, "WOPX"),
    "ewadd": (0xD0, "EWOP"), "ewmul": (0xD1, "EWOP"), "ewsum": (0xD2, "EWOP"),
    "mqx": (0xE0, "MOPX"), "mmv": (0xE1, "MOPX"),
    "mcl": (0xE2, "MOPX"), "mtr": (0xE3, "MOPX"),
    # SYS 扩展
    "nuke": (0xF2, "SYS"), "dump": (0xF3, "SYS"),
    "assert": (0xF5, "SYS"), "verify": (0xF6, "SYS"),
})
# qslc 的宽 LOAD_IMMEDIATE 形态: 0x80/subop7 的载荷整字直接写 rd。
# 它不是 v3.4 PAGE0 的 72 条基础指令，单独命名以免与 MSP 宽形态混淆。
OPCODE_TABLE["lli"] = (0x8F, "GWIDE")
# v3.4 SSOT 把 0x80/0x81 两枚 GOLDEN WIDE 控制字也算进 72 条；解码器在
# decode_words 里先按控制字消费，这两个条目用于覆盖审计/编码表完整性。
OPCODE_TABLE["gwide"] = (0x80, "GWIDE")
OPCODE_TABLE["gwide3"] = (0x81, "GWIDE")


OPCODE_TO_NAME: Dict[int, str] = {v[0]: k for k, v in OPCODE_TABLE.items()}
OPCODE_TO_FAMILY: Dict[int, str] = {v[0]: v[1] for k, v in OPCODE_TABLE.items()}

# Wide-imm subop -> the base opcode whose formula applies with imm = full payload.
# [CONSULT] sim.rs::load_qis_binary (the spec only says "six ops have a LONG form").
WIDE_SUBOP_TABLE: Dict[int, str] = {
    0: "msp", 1: "qft", 2: "qwt", 3: "ttc", 4: "emq_rabi", 5: "watt", 6: "msp",
}
# subop 6 is the "LONG_ADD2" shape: same arithmetic as msp, but two payload words
# that are folded together (imm = p0 + p1 mod 2^32).
WIDE_SUBOP_ADD2 = 6
WIDE_SUBOP_LLI = 7
WIDE_SUBOP_TABLE[WIDE_SUBOP_LLI] = "lli"

# ── v4.0 QSYN: 0xF4 prefix + op/rs/rd byte + imm32 = 2 words (qis_pkg.vh) ──
QSYN_PREFIX = 0xF4
QSYN_MNEMONICS: Dict[int, str] = {
    0x00: "QMEASZ_B", 0x01: "QMOV_Q2X", 0x02: "QMOV_X2Q",
    0x03: "QEPR_ALLOC", 0x04: "QEPR_FREE", 0x05: "QEPR_CX",
    0x06: "QCSR_RD", 0x07: "QCSR_WR", 0x08: "QDELEG", 0x09: "QRECV",
}
QSYN_EXT = 0xFF

# ── SSOT 活读: 72 条 v3.4 PAGE0 的码位来自 qis_rtl/qis_pkg.vh，不靠第二份手抄 ──
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "..", "..", ".."))
QIS_PKG = os.path.join(REPO_ROOT, "qis_rtl", "qis_pkg.vh")


def load_ssot_opcodes(path: str = QIS_PKG) -> Dict[str, int]:
    """读取 `OP_* 8'hXX` define；排除 OP_V4_PREFIX（前缀标记，不是指令）。"""
    out: Dict[str, int] = {}
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = re.match(r"\s*`define\s+(OP_[A-Z0-9_]+)\s+8'h([0-9A-Fa-f]{2})", line)
            if not m:
                continue
            name, val = m.group(1), int(m.group(2), 16)
            if name == "OP_V4_PREFIX":
                continue          # 0xF4 is a prefix, not a PAGE0 instruction
            out[name] = val
    return out


def ssot_page0_opcodes(path: str = QIS_PKG) -> Dict[str, int]:
    """PAGE0 72 条；活跃读取 SSOT，文件缺失/计数漂移直接抛 QIS2Error。"""
    ops = load_ssot_opcodes(path)
    if len(ops) != 72:
        raise QIS2Error("qis_pkg.vh PAGE0 define count = %d, expected 72 (%s)"
                        % (len(ops), path))
    return ops





class QIS2Error(Exception):
    """Raised for any structural / integrity violation of a QIS2 image."""


@dataclass
class Instruction:
    """One decoded instruction (wide forms occupy several container words)."""
    addr: int               # word index of the instruction's first word
    n_words: int            # container words consumed
    opcode: int             # effective opcode (base opcode for wide forms)
    mnemonic: str           # spec name, or "wide_<name>" for wide-imm encodings
    family: str
    rd: int
    rs1: int
    rs2: int                # 0 for wide forms (control word has a subop there)
    imm: int                # u32 (wide: full 32-bit payload / folded payloads)
    raw: Tuple[int, ...] = ()   # the raw container words
    wide_subop: Optional[int] = None

    def __str__(self) -> str:
        tail = " #%d" % self.imm
        return "%s r%d, r%d, r%d%s" % (self.mnemonic, self.rd, self.rs1, self.rs2, tail)


@dataclass
class QIS2Image:
    path: str
    version: int
    n_words: int
    entry: int
    instructions: List[Instruction] = field(default_factory=list)
    checksum_stored: Optional[int] = None
    checksum_computed: Optional[int] = None
    checksum_verified: Optional[bool] = None      # None = version < 0x0300
    payload_end: int = HEADER_LEN                 # byte offset just past the instruction words
    file_size: int = 0
    trailer_bytes: int = 0

    @property
    def word_count(self) -> int:
        return sum(i.n_words for i in self.instructions)

    def disasm(self) -> List[str]:
        return ["[%3d] %s" % (i.addr, str(i)) for i in self.instructions]


def _u16(b: bytes, off: int) -> int:
    return struct.unpack_from("<H", b, off)[0]


def _u32(b: bytes, off: int) -> int:
    return struct.unpack_from("<I", b, off)[0]


def _u64(b: bytes, off: int) -> int:
    return struct.unpack_from("<Q", b, off)[0]


def decode_words(data: bytes, n_words: int, start: int = HEADER_LEN) -> List[Instruction]:
    """Decode an instruction stream of n_words little-endian 32-bit words."""
    out: List[Instruction] = []
    off = start
    wi = 0
    while wi < n_words:
        if off + 4 > len(data):
            raise QIS2Error(
                "truncated instruction stream: word %d of %d is incomplete "
                "(buffer holds %d bytes)" % (wi, n_words, len(data)))
        ctrl = _u32(data, off)
        low = ctrl & 0xFF
        if low == QSYN_PREFIX:
            # QSYN 8B: 0xF4 prefix + (qsyn_op, rs, rd) byte + imm32 payload.
            if off + 8 > len(data):
                raise QIS2Error(
                    "QSYN instruction at word %d: missing imm32 payload word" % wi)
            payload = _u32(data, off + 4)
            qsyn_op = (ctrl >> 8) & 0xFF
            rs = (ctrl >> 16) & 0xF
            rd = (ctrl >> 20) & 0xF
            if qsyn_op == QSYN_EXT:
                raise QIS2Error(
                    "QSYN instruction at word %d: 0xFF is the page-extension marker, "
                    "not an instruction" % wi)
            name = QSYN_MNEMONICS.get(qsyn_op)
            if name is None:
                raise QIS2Error("QSYN instruction at word %d: unknown qsyn_op 0x%02X"
                                % (wi, qsyn_op))
            out.append(Instruction(
                addr=wi, n_words=2, opcode=QSYN_PREFIX,
                mnemonic="qsyn_" + name.lower(), family="QSYN",
                rd=rd, rs1=rs, rs2=0, imm=payload,
                raw=(ctrl, payload), wide_subop=qsyn_op))
            wi += 2
            off += 8
            continue

        if low in (WIDE_CTRL_80, WIDE_CTRL_81):
            rd = (ctrl >> 8) & 0xF
            rs1 = (ctrl >> 12) & 0xF
            subop = (ctrl >> 16) & 0xF
            if subop not in WIDE_SUBOP_TABLE:
                raise QIS2Error("wide instruction at word %d: unknown subop %d" % (wi, subop))
            base = WIDE_SUBOP_TABLE[subop]
            base_op = OPCODE_TABLE[base][0]
            base_fam = OPCODE_TABLE[base][1]
            if subop == WIDE_SUBOP_ADD2:
                mnemonic = "wide_add2"      # 2-payload folded form has its own name
            elif subop == WIDE_SUBOP_LLI:
                mnemonic = "wide_lli"       # rd = payload word
            else:
                mnemonic = "wide_" + base
            if low == WIDE_CTRL_80:
                n_payload = 2 if subop == WIDE_SUBOP_ADD2 else 1
            else:
                n_payload = (ctrl >> 28) & 0xF
                if n_payload == 0:
                    raise QIS2Error(
                        "wide(0x81) instruction at word %d declares K=0 payload words" % wi)
            need = off + 4 + 4 * n_payload
            if need > len(data):
                raise QIS2Error(
                    "wide instruction at word %d: %d payload word(s) requested, "
                    "buffer too short" % (wi, n_payload))
            payloads = [_u32(data, off + 4 + 4 * j) for j in range(n_payload)]
            imm = sum(payloads) & 0xFFFFFFFF          # folding is additive mod 2^32
            raw = tuple([ctrl] + payloads)
            out.append(Instruction(
                addr=wi, n_words=1 + n_payload, opcode=base_op,
                mnemonic=mnemonic, family=base_fam,
                rd=rd, rs1=rs1, rs2=0, imm=imm, raw=raw, wide_subop=subop))
            wi += 1 + n_payload
            off += 4 + 4 * n_payload
            continue
        name = OPCODE_TO_NAME.get(low)
        if name is None:
            raise QIS2Error("unknown opcode 0x%02X at word %d (word=0x%08X)" % (low, wi, ctrl))
        # ── C47: EWOP (0xD0/D1/D2) 是 8B 定长 (2 字) ──
        # 真值: qis_rtl/qis_pkg.vh:161-166 ("8B 定长 (2 字)") 与
        # qis_rtl/qis_pipeline.v:299-302 (if_is_ewop => 取指 PC+2)。
        # 载荷字按规格消费但不参与语义 (真核波场单元不读它)。
        n_payload = 1 if (low & 0xF0) == 0xD0 else 0
        if n_payload:
            if off + 4 + 4 * n_payload > len(data):
                raise QIS2Error("EWOP at word %d: missing its second word" % wi)
        out.append(Instruction(
            addr=wi, n_words=1 + n_payload, opcode=low, mnemonic=name,
            family=OPCODE_TO_FAMILY[low],
            rd=(ctrl >> 8) & 0xF, rs1=(ctrl >> 12) & 0xF, rs2=(ctrl >> 16) & 0xF,
            imm=(ctrl >> 20) & 0xFFF, raw=(ctrl,)))
        wi += 1 + n_payload
        off += 4 + 4 * n_payload
    return out


def parse_image(data: bytes, path: str = "<bytes>") -> QIS2Image:
    """Parse a complete QIS2 image, including the integrity trailer."""
    if len(data) < HEADER_LEN:
        raise QIS2Error("file too short for a QIS2 header: %d bytes" % len(data))
    if data[:4] != MAGIC:
        raise QIS2Error("bad magic %r (expected b'QIS2')" % data[:4])
    version = _u16(data, 4)
    n_words = _u32(data, 6)
    entry = _u64(data, 10)
    insts = decode_words(data, n_words, HEADER_LEN)
    img = QIS2Image(path=path, version=version, n_words=n_words, entry=entry,
                    instructions=insts, file_size=len(data))
    img.payload_end = HEADER_LEN + 4 * n_words
    img.trailer_bytes = len(data) - img.payload_end
    if version >= CHECKSUM_MIN_VERSION:
        if len(data) < img.payload_end + 4:
            raise QIS2Error("version 0x%04X requires a 4-byte checksum trailer" % version)
        stored = _u32(data, len(data) - 4)
        computed = sum(data[:len(data) - 4]) & 0xFFFFFFFF
        img.checksum_stored = stored
        img.checksum_computed = computed
        img.checksum_verified = (stored == computed)
        if stored != computed:
            raise QIS2Error("checksum mismatch: stored 0x%08X computed 0x%08X" % (stored, computed))
    return img


def load(path: str) -> QIS2Image:
    with open(path, "rb") as fh:
        return parse_image(fh.read(), path)


# ---------------------------------------------------------------------------
# Encoding helpers (used by vectors.py to build synthetic QIS2 images)
# ---------------------------------------------------------------------------
def encode_inst(name: str, rd: int = 0, rs1: int = 0, rs2: int = 0, imm: int = 0) -> List[int]:
    """Encode one instruction to 1+ container words.

    Uses the wide form only when imm does not fit in 12 bits and the opcode has
    a LONG form (mirrors the compiler's documented rule).
    """
    op = OPCODE_TABLE[name][0]
    for r in (rd, rs1, rs2):
        if not 0 <= r <= 15:
            raise QIS2Error("register index out of range: %d" % r)
    if imm <= 0xFFF:
        return [((imm & 0xFFF) << 20) | ((rs2 & 0xF) << 16) | ((rs1 & 0xF) << 12)
                | ((rd & 0xF) << 8) | op]
    subop = {v: k for k, v in WIDE_SUBOP_TABLE.items() if k != WIDE_SUBOP_ADD2}.get(name)
    if subop is None:
        raise QIS2Error("immediate 0x%X does not fit 12 bits and '%s' has no LONG form" % (imm, name))
    ctrl = WIDE_CTRL_80 | ((rd & 0xF) << 8) | ((rs1 & 0xF) << 12) | ((subop & 0xF) << 16)
    return [ctrl, imm & 0xFFFFFFFF]


def build_image(words: List[int], version: int = CHECKSUM_MIN_VERSION) -> bytes:
    """Assemble a complete QIS2 image (header + stream + minimal trailer + checksum)."""
    body = bytearray()
    body += MAGIC
    body += struct.pack("<H", version)
    body += struct.pack("<I", len(words))
    body += struct.pack("<Q", 0)
    for w in words:
        body += struct.pack("<I", w & 0xFFFFFFFF)
    body += struct.pack("<I", 0)      # symbol count
    body += struct.pack("<I", 0)      # debug info offset
    if version >= CHECKSUM_MIN_VERSION:
        body += struct.pack("<I", sum(body) & 0xFFFFFFFF)
    return bytes(body)


if __name__ == "__main__":
    import sys
    for p in sys.argv[1:]:
        img = load(p)
        print("%s: version=0x%04X words=%d entry=%d checksum=%s" % (
            p, img.version, img.n_words, img.entry, img.checksum_verified))
        for line in img.disasm():
            print("   " + line)
