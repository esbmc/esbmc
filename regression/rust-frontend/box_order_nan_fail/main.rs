fn main() {
    let (a, b) = (Box::new(esbmc::any_f32()), Box::new(1.0));
    assert!(a < b || a >= b);
}
