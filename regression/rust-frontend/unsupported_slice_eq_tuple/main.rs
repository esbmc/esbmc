fn main() {
    let a = [(1u8, 2u8)];
    let b = [(1u8, 2u8)];
    let x: &[(u8, u8)] = &a;
    let y: &[(u8, u8)] = &b;
    assert!(x == y);
}
