fn main() {
    let (x, y) = (esbmc::any_u8(), esbmc::any_u32());
    let mut v = [(x, y), (2, 3)];
    v.swap(0, 1);
    assert!(v[1] == (x, y));
    assert!(v[0] == (x, y));
}
