// `c` is an `Fn` closure: calling it as `FnOnce` goes through rustc's shim,
// which also drops the closure and its captured box.
fn main() {
    let b = Box::new(1u8);
    let c = move || *b;
    let f: Box<dyn FnOnce() -> u8> = Box::new(c);
    assert!(f() == 1);
}
