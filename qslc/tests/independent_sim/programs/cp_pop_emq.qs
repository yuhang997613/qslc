// Cross-check program: POP (POE/PTR/PQC) + EMQ (RABI/CPMG).
fn main() {
    let a: scalar = 9;
    let c: scalar = pop_poe(a);
    let d: scalar = pop_ptr(a);
    let e: scalar = pop_pqc(a);
    let f: scalar = emq_cpmg(a);
    let g: scalar = emq_rabi(a, 6);
    barrier;
    return g;
}
