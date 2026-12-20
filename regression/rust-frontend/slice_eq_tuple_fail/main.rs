fn main() {
    let a = [(1u8, esbmc::any_u8()), (3u8, 4u8)];
    let b = [(1u8, 2u8), (3u8, 4u8)];
    let x: &[(u8, u8)] = &a;
    assert!(x != &b[..]);
}
