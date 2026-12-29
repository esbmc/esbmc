use std::collections::HashMap;

// The new entry may be stored where the removed one was.
// esbmc-oracle: random hasher
fn main() {
    let mut m = HashMap::from([(1u8, 10u64)]);
    let p: *mut u64 = m.get_mut(&1).unwrap();
    m.remove(&1);
    m.insert(2, 20);
    unsafe { *p = 99 };
    assert!(m[&2] == 20);
}
