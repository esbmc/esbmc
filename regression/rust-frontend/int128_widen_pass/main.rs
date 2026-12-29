fn main() {
    let a = esbmc::any_u64();
    let b = esbmc::any_u64();
    let p = a as u128 * b as u128;
    assert!(p <= u64::MAX as u128 * u64::MAX as u128);
    assert!(p / 1 == p);
}
