use std::collections::HashMap;


fn main() {
    let mut m = HashMap::with_capacity(4);
    m.insert(0u8, 5u64);
    let p: *const u64 = &m[&0];
    m.shrink_to_fit();
    assert!(unsafe { *p } == 5);
}
