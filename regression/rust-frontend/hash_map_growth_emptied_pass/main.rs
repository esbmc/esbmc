use std::collections::HashMap;


// An emptied map keeps its table: that of seven entries.
fn main() {
    let mut m = HashMap::with_capacity(4);
    m.insert(0u8, 5u64);
    m.clear();
    m.insert(1, 6);
    let sum: u64 = m.drain().map(|(_, v)| v).sum();
    m.insert(2, sum);
    let p: *const u64 = &m[&2];
    m.reserve(6);
    assert!(unsafe { *p } == 6);
}
