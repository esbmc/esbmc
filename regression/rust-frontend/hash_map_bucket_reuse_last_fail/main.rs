use std::collections::HashMap;

// The new entry may take the bucket of either removed one.
// esbmc-oracle: random hasher
fn main() {
    let mut m = HashMap::from([(1u8, 10u64), (2, 20)]);
    let p: *mut u64 = m.get_mut(&2).unwrap();
    m.remove(&1);
    m.remove(&2);
    m.insert(3, 30);
    unsafe { *p = 99 };
    assert!(m[&3] == 30);
}
