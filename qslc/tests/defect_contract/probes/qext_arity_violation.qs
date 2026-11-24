fn main() {
    let a: wave = qq(3);
    // qext 族 (v3.4 QOP 扩族) 参数个数越界 -> 必须拒绝并给出行列号。
    //
    // 2026-09-30 修正（原探针前提是错的，记录在此以免重犯）：
    //   原探针写 qenergy(a, 1) 并断言"必须拒绝"，但当时实测口径不是这样。
    //   docs/evidence/qsl_op_surface.json（claim=measured，同一 qslc 二进制）实测
    //   qenergy 的合法区间是 **1..3**：0 / 4 / 5 个参数才报错。
    //   2 个参数会被接受，多出的操作数落进 rs2/#imm 字段；而 QENERGY 执行时
    //   只写 gpr[rd]（场能量归约），这些字段被忽略 —— 实测 1 / 2 / 3 个参数的三个
    //   版本仿真结果逐字节一致，所以那是"区间宽松"，不是"参数被吞导致结果错误"。
    //   因此本探针改为真正越界的 4 个参数：expected 1..3, got 4。
    //
    // 2026-10-07 更新（F10 修复后）：区间已按执行单元读口收紧为 **1..1**
    //   （qslc/src/hir.rs builtin_arity_base: "qload" | "qenergy" => (1, 1)）。
    //   于是 2 / 3 / 4 个参数全部越界，本探针的 4 参数仍被拒绝，诊断文案变为
    //   "expected 1, got 4"（与 run_contract.py 的断言同步）。
    let e: scalar = qenergy(a, 1, 2, 3);
    barrier;
    return e;
}
