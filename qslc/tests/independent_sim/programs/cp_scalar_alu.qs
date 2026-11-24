// Cross-check program: SCALAR family (PASS/ADD/MUL) via the front-end
// arithmetic dialect.  Written for qslc/tests/independent_sim/.
fn main() {
    let a: scalar = 7;
    let b: scalar = 3;
    let c: scalar = a + b;
    let d: scalar = c * b;
    let e: scalar = a + 5;
    barrier;
    return d;
}
