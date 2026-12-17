fn main() {
    let a = esbmc::any_bool();
    let b = a;
    assert!(!(a >= b));
}
