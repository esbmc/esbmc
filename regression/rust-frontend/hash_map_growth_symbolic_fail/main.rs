use std::collections::HashMap;

fn main() {
    let k = esbmc::any_u8();
    let mut m = HashMap::from([(0u8, 5u64), (1, 6), (2, 7)]);
    let p: *const u64 = &m[&0];
    m.entry(k).or_insert(8);
    assert!(unsafe { *p } == 5);
}
