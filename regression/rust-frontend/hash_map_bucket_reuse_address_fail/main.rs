use std::collections::HashMap;

// esbmc-oracle: random hasher
fn main() {
    let mut m = HashMap::from([(1u8, 10u64)]);
    let p: *const u64 = &m[&1];
    m.remove(&1);
    m.insert(2, 20);
    let q: *const u64 = &m[&2];
    assert!(p != q);
}
