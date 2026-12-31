fn main() {
    let x = esbmc::any_u16();
    let a = [[1, 2], [3, x]];
    let b = [[1u16, 2], [3, 4]];
    assert!(a[0] == b[0]);
    assert!(a == b);
}
