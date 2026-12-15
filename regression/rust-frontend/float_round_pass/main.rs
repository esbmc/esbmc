fn main() {
    let x = esbmc::any_f32();
    if x.is_finite() {
        assert!(x.floor() <= x && x <= x.ceil());
        assert!(x.trunc().abs() <= x.abs() && x.trunc() == x.trunc().round());
        assert!(x.fract().abs() < 1.0);
    }
}
