use std::collections::HashMap;


// `insert` makes room before it looks for the key.
fn main() {
    let mut m = HashMap::from([(0u8, 5u64), (1, 6), (2, 7)]);
    let p: *const u64 = &m[&0];
    m.insert(1, 8);
    assert!(unsafe { *p } == 5);
}
