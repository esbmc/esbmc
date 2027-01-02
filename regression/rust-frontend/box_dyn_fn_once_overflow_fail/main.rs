fn main() {
    let k = esbmc::any_u8();
    let f: Box<dyn FnOnce(u8) -> u8> = Box::new(move |v| v + k);
    let _ = f(200);
}
