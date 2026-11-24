fn main() {
    let a: scalar = 7;
    let b: scalar = 3;
    let c: scalar = mac(a, b);
    let d: scalar = mma(a, b, 5);
    let e: scalar = msp(a, 9);
    let f: scalar = mrt(a, 4);
    let g: scalar = ttc(7);
    let h: scalar = ttm(a);
    let i: scalar = ttq(a);
    barrier;
    return c;
}
