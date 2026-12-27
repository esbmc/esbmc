fn main() {
    let mut v = vec![1u8, 2, 3];
    std::mem::forget(v.splice(1..2, [4]));
    assert!(v.len() == 3);
}
