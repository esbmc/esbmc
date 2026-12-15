fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x > 0);
    let b = x.ilog2();
    assert!(b <= 31);
    assert!((1u64 << b) <= x as u64 && (x as u64) < (1u64 << (b + 1)));
    assert!(x.checked_ilog2() == Some(b));
    let d = x.ilog10();
    assert!(d <= 9);
    assert!(x.checked_ilog10() == Some(d));
    let y = esbmc::any_i16();
    esbmc::assume(y > 0);
    assert!(y.ilog2() <= 14);
    assert!(y.ilog10() <= 4);
    let z = esbmc::any_i32();
    esbmc::assume(z <= 0);
    assert!(z.checked_ilog2().is_none());
    assert!(z.checked_ilog10().is_none());
}
