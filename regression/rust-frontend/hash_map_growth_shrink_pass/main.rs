use std::collections::HashMap;


fn main() {
    let mut m = HashMap::from([(0u8, 5u64), (1, 6)]);
    let p: *const u64 = &m[&0];
    m.shrink_to_fit();
    assert!(unsafe { *p } == 5);
}
