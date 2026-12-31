fn main() {
    let x = esbmc::any_u8();
    let mut a = [(x, true), (2, false), (3, true)];
    a.rotate_left(1);
    assert!(a[2].0 != 7);
}
