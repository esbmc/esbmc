// The keys are as wide as `usize`, so alloc stores the indices as `usize`.
fn main() {
    let k = [esbmc::any_u64(), esbmc::any_u64()];
    let mut v = [(k[0], 0u8), (k[1], 1)];
    v.sort_by_cached_key(|p| !p.0);
    assert!(v[0].0 >= v[1].0);
    assert!(v[0].0 != v[1].0 || v[0].1 == 0);
    assert!(k[v[0].1 as usize] == v[0].0 && k[v[1].1 as usize] == v[1].0);
}
