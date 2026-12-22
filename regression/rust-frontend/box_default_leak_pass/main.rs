fn main() {
    let b: Box<u64> = Box::default();
    assert!(*b == 0);
}
