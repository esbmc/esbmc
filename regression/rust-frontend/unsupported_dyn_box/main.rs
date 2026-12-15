fn main() {
    let b: Box<dyn Fn() -> u8> = Box::new(|| 1);
    assert!(b() == 1);
}
