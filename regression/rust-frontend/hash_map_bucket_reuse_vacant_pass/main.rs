use std::collections::hash_map::Entry;
use std::collections::HashMap;

// `entry` alone does not store an entry. The model takes the bucket already here.
// esbmc-oracle: random hasher
fn main() {
    let mut m = HashMap::from([(1u8, 10u64), (3, 30)]);
    let p: *const u64 = &m[&1];
    m.remove(&1);
    if let Entry::Vacant(entry) = m.entry(2) {
        assert!(*entry.key() == 2);
    }
    let _ = unsafe { *p };
}
