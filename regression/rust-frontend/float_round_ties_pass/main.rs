fn main() {
    let x = esbmc::any_f32();
    if x.is_finite() {
        assert!((x.round() - x).abs() <= 0.5);
        assert!((x.round_ties_even() - x).abs() <= 0.5);
    }
}
