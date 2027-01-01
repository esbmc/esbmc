// `c` is an `Fn` closure: calling it as `FnOnce` goes through rustc's shim,
// which also drops the closure and its captured box.
fn main() {
    let n = esbmc::any_u8();
    let b = Box::new(n);
    let c = move || *b;
    let f: Box<dyn FnOnce() -> u8> = Box::new(c);
    assert!(f() == n);
}
