fn each<F: FnMut(u8)>(mut f: F, a: [u8; 2]) {
    f(a[0]);
    f(a[1]);
}

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x < 100);
    let mut n = 0u8;
    each(|v| n += v, [x, 1]);
    // Holds if the closure updated a copy of n.
    assert!(n == 0 || n != 7);
}
