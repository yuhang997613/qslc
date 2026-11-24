fn main() {
    let a: scalar = qq(0);
    let b: scalar = qft(a);
    let c: scalar = mac(a, b);
    barrier;
    return c;
}
