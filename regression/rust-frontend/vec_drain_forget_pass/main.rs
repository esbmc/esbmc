fn main() {
    let a = esbmc::any_u8();
    let mut v = vec![a, 2, 3];
    std::mem::forget(v.drain(1..2));
    assert!(v.len() == 1 && v[0] == a);
}
