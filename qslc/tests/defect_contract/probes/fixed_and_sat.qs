fn main() {
    let half: float4 = float4(0.5, 0.5, 0.5, 0.5);
    let one: float4 = float4(1, 1, 1, 1);
    let d: scalar = dot(half, one);
    let big: float4 = float4(3, 3, 3, 3);
    let s: float4 = saturate(big);
    let e: scalar = dot(s, one);
    barrier;
    return e;
}
