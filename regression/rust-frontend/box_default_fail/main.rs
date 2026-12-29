fn main() {
    let b: Box<u32> = Box::default();
    assert!(*b == 1);
}
