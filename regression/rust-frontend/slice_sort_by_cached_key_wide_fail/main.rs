fn main() {
    let mut v = [esbmc::any_u8(), 5];
    v.sort_by_cached_key(|x| !u64::from(*x));
    assert!(v[0] <= v[1]);
}
