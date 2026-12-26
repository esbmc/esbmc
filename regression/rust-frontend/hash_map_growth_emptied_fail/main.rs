use std::collections::HashMap;


fn main() {
    let mut m = HashMap::with_capacity(4);
    m.insert(0u8, 5u64);
    m.clear();
    m.insert(2, 6);
    let p: *const u64 = &m[&2];
    m.reserve(7);
    assert!(unsafe { *p } == 6);
}
