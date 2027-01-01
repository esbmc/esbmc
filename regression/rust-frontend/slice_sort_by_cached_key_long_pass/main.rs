fn main() {
    let mut v: [u8; 24] = core::array::from_fn(|i| 24 - i as u8);
    v.sort_by_cached_key(|x| *x);
    assert!(v[0] == 1 && v[11] == 12 && v[23] == 24);
}
