fn main() {
    let x = esbmc::any_u8();
    let f: Box<dyn FnOnce() -> u8> = Box::new(move || x);
    std::mem::forget(f);
}
