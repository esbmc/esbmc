fn call<F: FnOnce() -> u8>(f: F) -> u8 {
    f()
}

fn main() {
    let x = esbmc::any_u8();
    let f: Box<dyn FnOnce() -> u8> = Box::new(move || x);
    assert!(call(f) == x);
}
