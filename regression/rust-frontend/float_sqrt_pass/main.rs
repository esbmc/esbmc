fn main() {
    let x = esbmc::any_f32();
    if x >= 0.0 {
        assert!(x.sqrt() >= 0.0);
    }
    if x < 0.0 {
        assert!(x.sqrt().is_nan());
    }
}
