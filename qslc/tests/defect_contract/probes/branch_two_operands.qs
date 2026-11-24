fn main() {
    let a: wave = wconv(4);
    let b: wave = wpool(a, 2);
    beq(a, b);
    return b;
}
