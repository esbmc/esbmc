fn main() {
    let a = [(1u8, esbmc::any_u8()), (3u8, 4u8)];
    let b = [(1u8, 2u8), (3u8, esbmc::any_u8())];
    let x: &[(u8, u8)] = &a;
    let y: &[(u8, u8)] = &b;
    assert!((x == y) == (a[0].1 == 2 && b[1].1 == 4));
    assert!(&a[..1] != &b[..0]);
}
