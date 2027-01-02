fn main() {
    let x = esbmc::any_u8();
    let a = [1u8, x];
    let v = [1u8, 2, 3];
    let s: &[u8] = &v[..2];
    assert!((a == *s) == (x == 2));
    assert!((*s == a) == (x == 2));
    assert!(a != v[..]);
    assert!((&a == &[1, 2]) == (x == 2));
}
