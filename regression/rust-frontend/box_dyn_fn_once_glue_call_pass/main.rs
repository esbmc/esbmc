// The coercion makes the closure an `FnOnce`, whose body drops the captured
// box when it returns: the call frees it once and leaks nothing.
fn main() {
    let n = esbmc::any_u8();
    let b = Box::new(n);
    let f: Box<dyn FnOnce() -> u8> = Box::new(move || *b);
    assert!(f() == n);
}
