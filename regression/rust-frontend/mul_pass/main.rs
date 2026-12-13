fn main() {
    let a = esbmc::any_i16();
    let b = esbmc::any_u16();
    esbmc::assume(a > -182 && a < 182);
    esbmc::assume(b < 256);
    let s = a * a;
    assert!(s >= 0 && s <= 32761);
    assert!(b * b <= 65025);
    assert!(-3i16 * 5 == -15);
}
