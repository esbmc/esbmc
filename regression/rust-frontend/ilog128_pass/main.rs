fn main() {
    let x = esbmc::any_u128();
    esbmc::assume(x > 0);
    let r = x.ilog10();
    assert!(r <= 38);
    let b = x.ilog2();
    assert!(b <= 127 && (1u128 << b) <= x);
    assert!(x.checked_ilog2() == Some(b));
    let y = esbmc::any_i128();
    assert!(y.checked_ilog10().is_some() == (y > 0));
}
