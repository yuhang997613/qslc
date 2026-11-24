fn main() {
    let p: wave = qq(3);
    let f: wave = qft(p, 5);
    let w: wave = qwt(f, 10);
    let e: wave = qent(p, w);
    let c: wave = wconv(5);
    let a: wave = watt(c, 8);
    let o: wave = wpool(a, 2);
    let n: wave = wnorm(o);
    barrier;
    return n;
}
