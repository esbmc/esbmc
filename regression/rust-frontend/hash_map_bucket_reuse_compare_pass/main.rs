use std::collections::HashMap;

// The entry of 3 has kept its bucket. The model frees the one of the removed entry,
// and a comparison with a pointer to freed memory fails.
// esbmc-oracle: random hasher
fn main() {
    let mut m = HashMap::from([(1u8, 10u64), (3, 30)]);
    let p: *const u64 = &m[&1];
    m.remove(&1);
    m.insert(2, 20);
    let q: *const u64 = &m[&3];
    assert!(p != q);
}
