fn main() {
    let a: scalar = 9;
    let b: scalar = 4;
    let p: scalar = ld(a);
    let q: scalar = pop_poe(a);
    let r: scalar = pop_ptr(a);
    let s: scalar = pop_pqc(a);
    let t: scalar = emq(a);
    let u: scalar = emq_cpmg(a);
    barrier;
    return u;
}
