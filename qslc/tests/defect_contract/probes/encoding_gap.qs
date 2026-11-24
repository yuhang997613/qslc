fn main() {
    let a: float4 = float4(1, 2, 3, 4);
    let b: scalar = dot(a, a);
    barrier;
    return b;
}
