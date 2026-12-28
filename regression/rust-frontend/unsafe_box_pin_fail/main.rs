fn main() {
    let x = esbmc::any_u32();
    let p = Box::pin(x);
    assert!(*p != x);
}
