fn main() {
    let x = esbmc::any_f32();
    esbmc::assume(x >= 0.0 && x < 16777216.0);
    let r = x as u128;
    assert!(r as f32 <= x && x < r as f32 + 1.0);
}
