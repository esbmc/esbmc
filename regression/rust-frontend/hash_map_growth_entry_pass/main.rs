use std::collections::HashMap;


// `entry` makes room only for a new key.
fn main() {
    let mut m = HashMap::from([(0u8, 5u64), (1, 6), (2, 7)]);
    let p: *const u64 = &m[&0];
    *m.entry(1).or_insert(0) = 8;
    assert!(unsafe { *p } == 5);
}
