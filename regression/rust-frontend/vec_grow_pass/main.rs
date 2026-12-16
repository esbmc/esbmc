fn main() {
    let a = esbmc::any_u8();
    let mut v: Vec<u8> = Vec::with_capacity(1);
    v.push(a);
    v.push(20);
    assert!(v.len() == 2);
    assert!(v[0] == a);
    assert!(v[1] == 20);
}
