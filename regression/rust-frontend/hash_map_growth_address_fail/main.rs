use std::collections::HashMap;

// Safe code can compare the old address of an entry with the new one.
fn main() {
    let mut m = HashMap::from([(0u8, 5u64), (1, 6), (2, 7)]);
    let p: *const u64 = &m[&0];
    m.entry(3).or_insert(8);
    assert!(p == &raw const m[&0]);
}
