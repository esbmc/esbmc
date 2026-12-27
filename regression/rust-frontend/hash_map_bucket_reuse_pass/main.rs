use std::collections::HashMap;

// The new entry never takes the bucket of one that is still there.
// esbmc-oracle: random hasher
fn main() {
    let mut m = HashMap::from([(1u8, 10u64), (3, 30)]);
    let p: *const u64 = &m[&3];
    m.remove(&1);
    m.insert(2, 20);
    let q: *const u64 = &m[&2];
    assert!(p != q);
    assert!(p == &m[&3] as *const u64);
    assert!(m[&2] == 20 && m[&3] == 30);
    assert!(m.len() == 2 && !m.contains_key(&1));
}
