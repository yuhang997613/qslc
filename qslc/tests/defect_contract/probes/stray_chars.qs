fn main() {
    let psi: wave;
    let conv: wave;
    let attn: wave;
    let pool: wave; @

    psi = wconv(4);
    conv = watt(psi, 8);
    attn = wpool(conv, 2);
    pool = mrt(attn); # $ ?

    barrier;
    return pool;
}
