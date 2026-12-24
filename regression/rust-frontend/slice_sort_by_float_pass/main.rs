fn main() {
    let mut v = [esbmc::any_f32(), esbmc::any_f32()];
    esbmc::assume(!v[0].is_nan() && !v[1].is_nan());
    v.sort_by(|x, y| x.partial_cmp(y).unwrap());
    assert!(v[0] <= v[1]);
}
