fn main() {
    let y = esbmc::any_i128();
    esbmc::assume(y < 0);
    assert!(i128::MIN <= y);
    assert!((y as u128) > i128::MAX as u128);
    assert!(y >> 127 == -1);
    assert!((y as i64 as i128) == (y as i64) as i128);
}
