// Closures that own a box: a `dyn Fn` is called through the box and frees its
// capture when dropped; a `dyn FnOnce` that consumes its capture frees it in
// the call, and one that is never called frees it when dropped.
fn main() {
    let v = esbmc::any_u8();
    let (a, b, c) = (Box::new(v), Box::new(v), Box::new(v));
    let f: Box<dyn Fn() -> u8> = Box::new(move || *a);
    assert!(f() == v && f() == v);
    let g: Box<dyn FnOnce() -> Box<u8>> = Box::new(move || b);
    assert!(*g() == v);
    let _h: Box<dyn FnOnce() -> Box<u8>> = Box::new(move || c);
}
