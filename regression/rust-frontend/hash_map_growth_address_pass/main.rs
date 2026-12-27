use std::collections::HashMap;

// The table is full, but `1` is not a new key.
fn main() {
    let mut m = HashMap::from([(0u8, 5u64), (1, 6), (2, 7)]);
    let p: *const u64 = &m[&0];
    m.entry(1).or_insert(8);
    assert!(p == &raw const m[&0]);
}
