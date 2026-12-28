fn main() {
    let mut v = vec![1u8, 2, esbmc::any_u8(), 4];
    v.drain(..1);
    assert!(v[0] == 2 && v[2] == 4);
    assert!(v[1] != 77);
}
