fn main() {
    let col: wave = wconv(1);
    let d: wave = wpool(col, 2);
    let fb: wave = wcb(col, d, 15, 99);
    return fb;
}
