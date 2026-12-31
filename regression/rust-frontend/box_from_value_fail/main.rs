fn main() {
    let x = esbmc::any_u8();
    assert!(*Box::from(x) != x);
}
