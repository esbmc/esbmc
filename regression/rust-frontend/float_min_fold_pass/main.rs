fn main() {
    let a = [esbmc::any_f32(), 2.0, esbmc::any_f32()];
    // `f32::min` as a function value.
    let low = a.iter().copied().fold(f32::INFINITY, f32::min);
    assert!(low <= 2.0);
    assert!(!(a[0] < low) && !(a[2] < low));
}
