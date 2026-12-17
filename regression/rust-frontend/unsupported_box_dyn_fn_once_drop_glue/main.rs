fn main() {
    let b = Box::new(1u8);
    let f: Box<dyn FnOnce() -> u8> = Box::new(move || *b);
    assert!(f() == 1);
}
