use std::collections::hash_map::Entry;
use std::collections::HashMap;

// A removed entry makes room for another one, in a table this small.
fn main() {
    let mut m = HashMap::from([(0u8, 5u64), (1, 6)]);
    let p: *const u64 = &m[&0];
    for i in 2..4 {
        m.insert(i, 7);
        m.remove(&i);
    }
    m.entry(4).or_insert(8);
    if let Entry::Occupied(entry) = m.entry(4) {
        entry.remove();
    }
    m.insert(5, 9);
    assert!(unsafe { *p } == 5);
}
