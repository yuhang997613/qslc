fn main() {
    let a: scalar = 9;
    let b: scalar = 4;
    let c: scalar = sec_filter(a, b);
    let d: scalar = pqc_kem(a, b);
    let e: scalar = pqc_sign(a, b);
    let f: scalar = qkd_detect(a);
    let g: scalar = hyb_hmac(a, b);
    let h: scalar = hyb_hpack(a);
    let i: scalar = hyb_hunpack(a);
    barrier;
    return i;
}
