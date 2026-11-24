"""Regression locks for the RTL bridge (defects C48 and C49).

Both defects had the same shape: an instrument that reported success without doing its
job.  A test is the only thing that keeps such a fix fixed, because the failure mode of a
vacuous check is indistinguishable from a pass.

C48 -- `_parse_state_line` matched `gpr(\\d+)=0x..` while the testbench prints
       `gpr          0=0x0000000f` (alignment padding), so it extracted nothing and the
       comparison downstream read an empty extraction as agreement.
C49 -- `load_qis2_stream` applied the QIS2 -> core field permutation to *every* word,
       including the payload words of wide instructions, which are raw data.  A constant
       of 5000 (0x1388) reached the core as 0x88310000.

Run:  python qslc/tests/independent_sim/test_rtl_bridge.py
"""
import os
import struct
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)

from weave_summer_os.drivers.rtl_driver import RTLBackend, _parse_state_line  # noqa: E402

# What rtl_driver_tb.v actually prints, copied from a live run (padding included).
STATE_LINE = (
    "STATE: n_insts=35 hlt_pc=0x0022 pc=0x25 halted=1 barrier=0 cycles=47 "
    "acc=0x0000000000000000 "
    "gpr          0=0x0000000f gpr          1=0x0000000f gpr          2=0x00000c00 "
    "gpr          3=0x00000c00 gpr          4=0xxxxxxxxx gpr          5=0x00000000 "
    "gpr          6=0x00000000 gpr          7=0x00000000 gpr          8=0x00000000 "
    "gpr          9=0x00000000 gpr         10=0x00000000 gpr         11=0x00000000 "
    "gpr         12=0x00000000 gpr         13=0x00000000 gpr         14=0x00000000 "
    "gpr         15=0x00000000 "
    "psi_re          0=0x0001 psi_re          1=0x0002 "
    "psi_im          0=0x0003 psi_im          1=0x0004"
)


class TestStateLineParsing(unittest.TestCase):
    """C48: the reader must tolerate the testbench's alignment padding."""

    def test_padded_registers_are_extracted(self):
        st = _parse_state_line(STATE_LINE)
        self.assertIn("gpr", st, "GPRs must be extracted from the padded dump")
        self.assertEqual(len(st["gpr"]), 15,
                         "r4 is printed as x and must be skipped, not invented")
        self.assertEqual(st["gpr"][0], 0x0F)
        self.assertEqual(st["gpr"][2], 0x0C00)

    def test_psi_lanes_are_extracted(self):
        st = _parse_state_line(STATE_LINE)
        self.assertIn("psi_re", st)
        self.assertIn("psi_im", st)
        self.assertEqual(st["psi_re"][:2], [1, 2])
        self.assertEqual(st["psi_im"][:2], [3, 4])

    def test_scalars_are_extracted(self):
        st = _parse_state_line(STATE_LINE)
        self.assertEqual((st["pc"], st["halted"], st["barrier"], st["hlt_pc"]),
                         (0x25, 1, 0, 0x22))
        self.assertTrue(st["state_dump"])

    def test_a_register_printed_as_x_is_absent_not_zero(self):
        # The whole point of C48: an unparsed field must not become a silent 0 that
        # happens to equal the reference's initial value.
        st = _parse_state_line(STATE_LINE)
        self.assertNotIn(4, st["gpr"], "an x lane must not be reported as a value")

    def test_missing_dump_yields_no_state(self):
        self.assertEqual(_parse_state_line("no state here"), {})

    def test_negative_control_the_old_pattern_finds_nothing(self):
        """The test must be able to fail. This is the exact expression that made C48
        invisible: it requires the digits to follow the key name immediately, and the
        testbench pads them, so it matches nothing -- and the comparison downstream read
        'nothing' as agreement."""
        import re
        old_pattern = re.findall(r"gpr(\d+)=0x([0-9a-fA-F]+)", STATE_LINE)
        self.assertEqual(old_pattern, [],
                         "the old pattern is supposed to fail on this input; if it starts "
                         "matching, this regression lock no longer proves anything")
        # and the current one does not
        self.assertTrue(_parse_state_line(STATE_LINE).get("gpr"))


class TestPayloadPassThrough(unittest.TestCase):
    """C49: only control words are permuted; payload words are raw data."""

    def _image(self, words, tmp):
        """Write a QIS2 image. `words` ends with the HLT trailer, which the header's
        word count excludes (that is the convention `load_qis2_stream` expects and that
        the compiler's emitter produces)."""
        body = bytearray()
        body += b"QIS2" + struct.pack("<H", 0x0300) + struct.pack("<I", len(words) - 1)
        body += struct.pack("<Q", 0)
        for w in words:
            body += struct.pack("<I", w & 0xFFFFFFFF)
        body += struct.pack("<I", 0) + struct.pack("<I", 0)
        body += struct.pack("<I", sum(body) & 0xFFFFFFFF)
        with open(tmp, "wb") as fh:
            fh.write(bytes(body))
        return tmp

    def _q(self, op, rd=0, rs1=0, rs2=0, imm=0):
        """qslc layout: op[7:0] dest[11:8] rs1[15:12] rs2[19:16] imm[31:20]."""
        return ((op & 0xFF) | ((rd & 0xF) << 8) | ((rs1 & 0xF) << 12)
                | ((rs2 & 0xF) << 16) | ((imm & 0xFFF) << 20))

    def test_wide_payload_is_not_permuted(self):
        tmp = os.path.join(HERE, "_bridge_probe.qis2")
        try:
            # wide MSP (0x80, subop 0) with payload 5000; then barrier; then HLT
            words = [self._q(0x80, 1, 0, 0, 0), 5000, self._q(0xF0), self._q(0xFF)]
            self._image(words, tmp)
            core = RTLBackend.load_qis2_stream(tmp)
            self.assertIn(5000, core,
                          "the payload word must arrive unchanged (0x1388)")
            self.assertNotIn(0x88310000, core,
                             "0x88310000 is what the old code produced by permuting it")
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def test_control_word_is_permuted(self):
        tmp = os.path.join(HERE, "_bridge_probe2.qis2")
        try:
            words = [self._q(0xF0), self._q(0xFF)]
            self._image(words, tmp)
            core = RTLBackend.load_qis2_stream(tmp)
            self.assertEqual(core[0] >> 24, 0xF0,
                             "the control word carries the opcode in the top byte")
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def test_lengths_follow_the_container_format(self):
        """0x80 -> 2 words, 0x81 -> 1+K, 0xDx/0xF4 -> 2, everything else -> 1."""
        cases = [
            ([self._q(0x80, 1, 0, 0, 0), 7], 2),
            ([self._q(0x81, 1, 0, 0, 0) | (2 << 28), 7, 8], 3),
            ([self._q(0xD1), 7], 2),
            ([self._q(0xF4), 7], 2),
            ([self._q(0x20, 1, 0, 0, 3)], 1),
        ]
        for words, want in cases:
            tmp = os.path.join(HERE, "_bridge_probe3.qis2")
            try:
                self._image(words + [self._q(0xFF)], tmp)
                core = RTLBackend.load_qis2_stream(tmp)
                # the stream plus the appended RTL-format HLT
                self.assertEqual(len(core), want + 1,
                                 "opcode 0x%02X" % (words[0] & 0xFF))
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)


if __name__ == "__main__":
    unittest.main(verbosity=2)
