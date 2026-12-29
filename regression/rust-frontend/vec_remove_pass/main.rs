fn main() {
    let a = esbmc::any_u8();
    let b = esbmc::any_u8();
    let c = esbmc::any_u8();
    let mut v = vec![a, b, c];
    let r = v.remove(1);
    assert!(r == b);
    assert!(v.len() == 2);
    assert!(v[0] == a && v[1] == c);
}
