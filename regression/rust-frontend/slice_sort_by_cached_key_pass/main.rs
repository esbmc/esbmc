fn main() {
    let k = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let mut v = [(k[0], 0u16), (k[1], 1), (k[2], 2)];
    v.sort_by_cached_key(|p| p.0);
    assert!(v[0].0 <= v[1].0 && v[1].0 <= v[2].0);
    // The sort is stable: equal keys keep their order.
    assert!(v[0].0 != v[1].0 || v[0].1 < v[1].1);
    assert!(v[1].0 != v[2].0 || v[1].1 < v[2].1);
    assert!(v[0].1 != v[2].1);
    assert!(k[v[0].1 as usize] == v[0].0);
    assert!(k[v[1].1 as usize] == v[1].0);
    assert!(k[v[2].1 as usize] == v[2].0);
}
