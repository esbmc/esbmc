// Each element is still owned once after the swaps.
fn main() {
    let mut v = [Box::new(8u8), Box::new(3)];
    v.sort_by_cached_key(|b| **b);
    assert!(*v[0] == 3 && *v[1] == 8);
}
