fn main() {
    let mut v = [30u8, 10, 20];
    v.sort_by_cached_key(|x| *x / 10);
    assert!(v[1] != 20);
}
