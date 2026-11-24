"""Disassemble a QIS2 binary's rd/rs1/rs2/imm, to read the operand shape of a realised site."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "qslc" / "tests" / "independent_sim"))
import isa_sim  # noqa: E402
import qis2  # noqa: E402

NAMES = {}


def main() -> int:
    path = sys.argv[1]
    img = qis2.load(path)
    for i, ins in enumerate(img.instructions):
        print("%3d  addr=%-4d op=0x%02X %-12s rd=%-2s rs1=%-2s rs2=%-2s imm=%s"
              % (i, ins.addr, ins.opcode, NAMES.get(ins.opcode, ""),
                 ins.rd, ins.rs1, ins.rs2, ins.imm))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
