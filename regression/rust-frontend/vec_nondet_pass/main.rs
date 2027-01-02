fn main() {
    let a = esbmc::any_u8();
    let b = esbmc::any_u8();
    let mut v: Vec<u8> = Vec::new();
    v.push(a);
    v.push(b);
    assert!(v[0] == a);
    assert!(v[1] == b);
}
