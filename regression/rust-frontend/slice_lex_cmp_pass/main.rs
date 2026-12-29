fn main() {
    let x = esbmc::any_u8();
    let a = [1u8, x, 7];
    let b = [1u8, 2];
    let s: &[u8] = &a[..2];
    let t: &[u8] = &b;
    assert!((s < t) == (x < 2));
    assert!((s <= t) == (x <= 2));
    assert!(s < &a[..]);
    assert!(&b[..] < &a[..2] || x <= 2);
}
