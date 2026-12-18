fn main() {
    let n = esbmc::any_u8();
    let a = [[1u8, 2], [3, n]];
    let b = [[1u8, 2], [3, n]];
    let x: &[[u8; 2]] = &a;
    assert!(x == &b[..]);
    assert!(x == &a[..]);
    // The first rows are equal, the second differ in the last byte.
    let c = [[1u8, 2], [3, n.wrapping_add(1)]];
    assert!(x != &c[..]);
    // Different lengths.
    assert!(x != &a[..1]);
}
