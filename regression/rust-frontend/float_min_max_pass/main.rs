fn main() {
    let x = esbmc::any_f32();
    let y = esbmc::any_f32();
    esbmc::assume(!x.is_nan() && !y.is_nan());
    let low = x.min(y);
    let high = x.max(y);
    assert!(low <= x && low <= y && (low == x || low == y));
    assert!(high >= x && high >= y && (high == x || high == y));
}
