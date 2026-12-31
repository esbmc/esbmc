fn main() {
    let a = [[1u8, 2], [3, 4]];
    let b = [[1u8, 2], [3, 5]];
    let x: &[[u8; 2]] = &a;
    assert!(x == &b[..]);
}
