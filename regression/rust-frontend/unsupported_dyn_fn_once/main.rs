fn main() {
    let b: Box<dyn FnOnce() -> u8> = Box::new(|| 1);
    assert!(b() == 1);
}
