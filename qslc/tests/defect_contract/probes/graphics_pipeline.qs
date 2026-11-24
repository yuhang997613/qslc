fn main() {
    let t0: wave = wtex(0, 0);
    let g0: wave = wgeo(0, 1);
    let a0: wave = watt(t0, 4);
    let c0: wave = wconv(g0, 8);
    let r0: wave = wrt(t0, c0);
    let col: wave = wrop(a0, r0, 0);
    let d0: wave = wdepth(col, r0, 3);
    let fb: wave = wcb(col, d0, 15);
    wsync();
    wpres(fb, 0);
    return fb;
}
