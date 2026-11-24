fn main() {
    let a: scalar = ttc(7);
    let b: scalar = qft(a);
    let v: float4 = float4(a, b, a, b);
    let w: float4 = float4(b, a, b, a);
    let d: scalar = dot(v, w);
    barrier;
    return d;
}
