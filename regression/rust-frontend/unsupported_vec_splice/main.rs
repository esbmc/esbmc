fn main() {
    let mut v = vec![1u8, 2, 3];
    v.splice(..1, [4, 5]);
    assert!(v.len() == 4);
}
