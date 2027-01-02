fn main() {
    let x = esbmc::any_u32();
    let p = Box::pin(x);
    assert!(*p == x);
    let q = Box::into_pin(Box::new(x));
    assert!(*q == x);
}
