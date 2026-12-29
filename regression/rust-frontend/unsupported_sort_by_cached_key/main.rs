fn main() {
    let mut v = [3u8, 1, 2];
    v.sort_by_cached_key(|x| *x);
    assert!(v[0] == 1);
}
