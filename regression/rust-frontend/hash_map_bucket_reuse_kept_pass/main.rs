use std::collections::HashMap;

// No entry was removed, so the new one has a bucket of its own.
// esbmc-oracle: random hasher
fn main() {
    let mut m = HashMap::from([(1u8, 10u64)]);
    let p: *mut u64 = m.get_mut(&1).unwrap();
    m.insert(2, 20);
    unsafe { *p = 99 };
    assert!(m[&2] == 20);
    assert!(m[&1] == 99);
}
