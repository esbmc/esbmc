fn main() {
    let mut v = vec![20u8, 3];
    v.sort_by_cached_key(|n| n.to_string());
    assert!(v[0] < v[1]);
}
