use std::collections::HashMap;

fn main() {
    let mut m = HashMap::from([(0u8, 5u64)]);
    let p: *const u64 = &m[&0];
    for i in 1..5 {
        m.insert(i, 0);
    }
    assert!(unsafe { *p } == 5);
}
