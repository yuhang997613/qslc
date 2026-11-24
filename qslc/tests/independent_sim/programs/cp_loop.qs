// Cross-check program: loop construct (the compiler eliminates the loop body
// scaffolding - kept to record that no BRH instruction is emitted).
fn main() {
    let i: scalar = 3;
    loop {
        let x: wave = wconv(3);
    }
    barrier;
    return i;
}
