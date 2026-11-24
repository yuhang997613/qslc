// Cross-check program: a loop whose body materialises a constant that does not fit the
// narrow immediate field, so the body contains a 2-word (wide) instruction.
//
// Why this program exists (defect C40-补, 2026-10-02): a branch offset is a WORD
// displacement (qis_rtl/qis_pipeline.v:300-302 steps if_pc_reg by 1/2/3 words and
// branch_target = ex_pc_snap + 1 + offset, where ex_pc_snap is a word address).
// If the compiler emits an instruction-count displacement instead, then whenever a
// 2-word instruction sits between a branch and its target the two spaces disagree.
// Here the wide `msp ..., #5000` sits inside the loop body, i.e. between the back edge
// and the condition test: with instruction-count offsets the back edge lands on the
// wide instruction, the condition is never re-tested, and the core never halts
// (measured on the RTL: halted=0 after 2001 cycles). With word offsets both the
// reference simulator and the RTL terminate with acc = 3 * 5000 = 15000.
fn main() {
    let i: scalar = 3;
    let acc: scalar = 0;
    while (i) {
        let acc = acc + 5000;
        let i = i - 1;
    }
    barrier;
    return acc;
}
