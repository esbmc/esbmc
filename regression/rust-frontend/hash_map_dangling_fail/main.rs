use std::collections::HashMap;

fn main() {
    let mut m = HashMap::from([(1u8, 5u8)]);
    let p: *const u8 = &m[&1];
    m.remove(&1);
    drop(m);
    assert!(unsafe { *p } == 5);
}
