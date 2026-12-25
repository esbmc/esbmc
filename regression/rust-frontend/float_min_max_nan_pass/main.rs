fn main() {
    let x = esbmc::any_f32();
    esbmc::assume(!x.is_nan());
    assert!(x.min(f32::NAN) == x);
    assert!(f32::NAN.min(x) == x);
    assert!(x.max(f32::NAN) == x);
    assert!(f32::NAN.max(x) == x);
    assert!(f32::NAN.min(f32::NAN).is_nan());
    assert!(f32::NAN.max(f32::NAN).is_nan());
}
