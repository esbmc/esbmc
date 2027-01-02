fn main() {
    let a = esbmc::any_u8();
    let b = esbmc::any_u8();
    let c = esbmc::any_u8();
    let mut v = vec![a, b, c];
    let r = v.swap_remove(0);
    assert!(r == a);
    assert!(v.len() == 2);
    assert!(v[0] == c && v[1] == b);
}
