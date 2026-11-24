fn main() {
    let a: scalar = 9;
    let c: scalar = msp(a, 5000);
    let d: scalar = qft(a, 9000);
    let e: scalar = qwt(a, 70000);
    let f: scalar = ttc(100000);
    let g: scalar = emq_rabi(a, 20000);
    barrier;
    return g;
}
