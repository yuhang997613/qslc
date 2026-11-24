fn main() {
    let a: scalar = ttc(7);
    let b: scalar = mac(a, a);
    barrier;
    return b;
}
