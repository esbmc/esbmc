fn main() {
    let mut v = vec![3u8, 20];
    v.sort_by_cached_key(|n| String::from(if *n == 3 { "b" } else { "a" }));
    assert!(v[0] == 20 && v[1] == 3);
}
