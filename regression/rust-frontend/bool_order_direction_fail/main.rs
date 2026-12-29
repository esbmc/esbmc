fn main() {
    let a = esbmc::any_bool();
    let b = esbmc::any_bool();
    esbmc::assume(!a);
    esbmc::assume(b);
    assert!(a > b);
}
