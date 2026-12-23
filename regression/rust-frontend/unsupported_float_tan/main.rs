fn main() {
    let x = esbmc::any_f32();
    // tan has no exactly specified result and no model yet.
    assert!(x.tan() == x.tan() || x.is_nan());
}
