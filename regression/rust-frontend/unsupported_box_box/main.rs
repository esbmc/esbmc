fn main() {
    let b = Box::new(Box::new(1u8));
    assert!(**b == 1);
}
