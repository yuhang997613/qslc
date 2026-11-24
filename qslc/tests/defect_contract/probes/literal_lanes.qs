fn main() {
    let v: float4 = float4(1, 2, 3, 4);
    let w: float4 = float4(4, 3, 2, 1);
    let d: scalar = dot(v, w);
    barrier;
    return d;
}
