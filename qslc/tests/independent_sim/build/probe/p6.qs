fn main() {
    let a: scalar = 9;
    let b: scalar = 4;
    beq(a, b);
    barrier;
    return a;
}
