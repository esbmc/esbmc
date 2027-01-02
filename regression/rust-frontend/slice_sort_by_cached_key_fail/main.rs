fn main() {
    let k = [esbmc::any_u8(), esbmc::any_u8()];
    let mut v = [(k[0], 0u16), (k[1], 1)];
    v.sort_by_cached_key(|p| p.0);
    assert!(v[0].0 < v[1].0 || v[0].1 > v[1].1);
}
