fn main() {
    let mut v = vec![1u8, 2, 3, esbmc::any_u8(), 5];
    v.drain(1..3);
    assert!(v.len() == 3);
    assert!(v[1] != 77);
}
