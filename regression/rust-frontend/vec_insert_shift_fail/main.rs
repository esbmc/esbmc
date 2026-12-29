fn main() {
    let a = esbmc::any_u8();
    let b = esbmc::any_u8();
    let c = esbmc::any_u8();
    let mut v = vec![a, b];
    v.insert(1, c);
    assert!(v[2] == c);
}
