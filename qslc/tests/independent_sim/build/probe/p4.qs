fn main() {
    let a: scalar = 9;
    let b: scalar = 4;
    let p: scalar = ld(a, 2);
    st(a, b, 3);
    let q: scalar = pop_poe(a, 11);
    let r: scalar = pop_ptr(a, 2);
    let s: scalar = pop_pqc(a);
    let t: scalar = emq(a, 6);
    let u: scalar = emq_cpmg(a);
    barrier;
    return u;
}
