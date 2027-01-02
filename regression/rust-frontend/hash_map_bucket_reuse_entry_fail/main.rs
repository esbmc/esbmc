use std::collections::hash_map::Entry;
use std::collections::HashMap;

// esbmc-oracle: random hasher
fn main() {
    let mut m = HashMap::from([(1u8, 10u64)]);
    let p: *mut u64 = m.get_mut(&1).unwrap();
    if let Entry::Occupied(entry) = m.entry(1) {
        entry.remove();
    }
    m.entry(2).or_insert(20);
    unsafe { *p = 99 };
    assert!(m[&2] == 20);
}
