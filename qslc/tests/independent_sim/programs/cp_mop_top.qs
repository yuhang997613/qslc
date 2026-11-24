// Cross-check program: MOP (MAC/MMA/MSP/MRT) + TOP (TTC/TTM/TTQ).
fn main() {
    let a: scalar = 7;
    let b: scalar = 3;
    let c: scalar = mac(a, b);
    let d: scalar = mma(a);
    let e: scalar = msp(a, 9);
    let f: scalar = mrt(a);
    let g: scalar = ttc(7);
    let h: scalar = ttm(a);
    let i: scalar = ttq(a);
    barrier;
    return c;
}
