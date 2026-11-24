fn main() {
    let a: wave = wconv(4);
    let c: scalar = mac(a);
    barrier;
    return c;
}
