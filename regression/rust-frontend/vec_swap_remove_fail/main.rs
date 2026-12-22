fn main() {
    let a = esbmc::any_u8();
    let b = esbmc::any_u8();
    let c = esbmc::any_u8();
    let mut v = vec![a, b, c];
    v.swap_remove(0);
    assert!(v[0] == b);
}
