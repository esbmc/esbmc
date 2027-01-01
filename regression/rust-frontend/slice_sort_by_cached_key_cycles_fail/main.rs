fn main() {
    let mut v = [40u8, 10, 60, 20, 30, 50];
    v.sort_by_cached_key(|x| *x / 10);
    assert!(v[3] != 40);
}
