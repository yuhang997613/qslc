fn main() {
    let q: scalar = qq(3);
    let m: scalar = ttc(5, 5);
    let bad: scalar = q + m;
    barrier;
    return bad;
}
