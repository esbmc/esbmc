fn main() {
    let a = esbmc::any_u8();
    let b = esbmc::any_u8();
    let c = esbmc::any_u8();
    let mut v = vec![a, b];
    v.insert(1, c);
    assert!(v.len() == 3);
    assert!(v[0] == a && v[1] == c && v[2] == b);
    v.insert(3, 7);
    assert!(v.len() == 4 && v[2] == b && v[3] == 7);
}
