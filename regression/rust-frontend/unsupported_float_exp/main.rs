fn main() {
    let x = esbmc::any_f32();
    // exp has no exactly specified result and no model yet.
    assert!(x.exp() >= 0.0 || x.is_nan());
}
