fn main() {
    let mut v = vec![1u8, 2];
    v.insert(1, 9);
    assert!(v[1] == 9);
}
