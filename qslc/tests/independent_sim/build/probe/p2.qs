fn main() {
    let a: scalar = 7;
    let b: scalar = 3;
    let c: scalar = add(a, b);
    let d: scalar = mul(c, b);
    let e: scalar = max(c, d);
    let f: scalar = pass(d);
    barrier;
    return f;
}
