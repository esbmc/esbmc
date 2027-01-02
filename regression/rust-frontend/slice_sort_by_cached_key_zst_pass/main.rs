fn main() {
    let mut units = [(), ()];
    let mut calls = 0u8;
    units.sort_by_cached_key(|_| calls += 1);
    assert!(calls == 2);
}
