fn main() {
    let mut v = vec![1u8, 2];
    for x in v.drain(..) {
        assert!(x > 0);
    }
}
