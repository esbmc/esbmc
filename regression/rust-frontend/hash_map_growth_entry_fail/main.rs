use std::collections::HashMap;


fn main() {
    let mut m = HashMap::from([(0u8, 5u64), (1, 6), (2, 7)]);
    let p: *const u64 = &m[&0];
    m.entry(3).or_insert(8);
    assert!(unsafe { *p } == 5);
}
