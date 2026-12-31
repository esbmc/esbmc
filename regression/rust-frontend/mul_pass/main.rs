fn main() {
    let a = esbmc::any_u32();
    assert!(a / 2 <= a);
    assert!(a / 2 * 2 >= a / 2);
    let n = esbmc::any_usize();
    esbmc::assume(n < 1000);
    assert!(n * 3 >= n);
    let s = esbmc::any_i16();
    esbmc::assume(s > -100 && s < 100);
    assert!(s * s >= 0);
    assert!(s * -1 == -s);
}
