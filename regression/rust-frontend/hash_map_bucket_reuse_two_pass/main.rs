use std::collections::HashMap;

// Two new entries never share a bucket.
// esbmc-oracle: random hasher
fn main() {
    let mut m = HashMap::from([(1u8, 10u64), (2, 20)]);
    m.remove(&1);
    m.remove(&2);
    m.insert(3, 30);
    m.insert(4, 40);
    let p: *const u64 = &m[&3];
    let q: *const u64 = &m[&4];
    assert!(p != q);
    assert!(m[&3] == 30 && m[&4] == 40);
}
