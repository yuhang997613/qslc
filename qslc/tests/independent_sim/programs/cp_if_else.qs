// Cross-check program: if/else construct (both arms are emitted unconditionally
// by the current compiler - no branch instruction appears in the binary).
fn main() {
    let i: scalar = 3;
    if (i) { let y: wave = watt(2); } else { let z: wave = wpool(2); }
    barrier;
    return i;
}
