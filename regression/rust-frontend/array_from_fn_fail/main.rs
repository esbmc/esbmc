fn main() {
    let x = esbmc::any_u8();
    let a: [u8; 3] = std::array::from_fn(|i| x.wrapping_mul(i as u8));
    assert!(a[0] == 0);
    assert!(a[1] == x);
    // a[2] is 2 * x, which equals x only for x == 0.
    assert!(a[2] == x);
}
