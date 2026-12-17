fn main() {
    let x = esbmc::any_u128();
    esbmc::assume(x < 1u128 << 100);
    assert!(x + 1 > x);
    assert!((x as u64 as u128) <= x);
    assert!(x >> 100 == 0);
    assert!((x << 20) >> 20 == x);
}
