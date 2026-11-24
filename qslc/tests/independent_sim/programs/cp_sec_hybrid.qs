// Cross-check program: SEC_HMAC/SEC_INTENT + HYBRID HADD/HMUL/H2LOG.
fn main() {
    let a: scalar = 9;
    let b: scalar = 4;
    let c: scalar = sec_hmac(a, b);
    let d: scalar = sec_intent(a, b);
    let e: scalar = hyb_hadd(a, b);
    let f: scalar = hyb_hmul(a, b);
    let g: scalar = hyb_h2log(a);
    barrier;
    return g;
}
