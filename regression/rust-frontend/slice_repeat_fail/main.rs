fn main() {
    let x = esbmc::any_u16();
    let v = [(1u8, x), (2, 7)].repeat(3);
    assert!(v[4].1 != 9);
}
