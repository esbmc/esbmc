use std::collections::HashMap;

// No call adds an entry or moves the table, so the bucket stays free.
// esbmc-oracle: random hasher
fn main() {
    let mut m = HashMap::from([(1u8, 10u64), (3, 30)]);
    let p: *const u64 = &m[&1];
    m.remove(&1);
    m.insert(3, 31);
    m.entry(3).or_insert(32);
    m.reserve(1);
    m.shrink_to_fit();
    let _ = unsafe { *p };
    assert!(m[&3] == 31);
}
