use std::collections::HashMap;


// A clone has a table of the same size.
fn main() {
    let mut m = HashMap::with_capacity(4);
    m.insert(0u8, 5u64);
    let mut n = m.clone();
    let p: *const u64 = &n[&0];
    n.reserve(6);
    assert!(unsafe { *p } == 5);
}
