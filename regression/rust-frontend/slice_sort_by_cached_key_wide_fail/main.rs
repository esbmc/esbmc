fn main() {
    let mut v = [esbmc::any_u64(), esbmc::any_u64()];
    v.sort_by_cached_key(|x| !*x);
    assert!(v[0] <= v[1]);
}
