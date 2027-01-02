use std::collections::BTreeMap;

fn main() {
    let x = esbmc::any_u8();
    let mut m = BTreeMap::new();
    m.insert(1u8, x);
    m.insert(0, 3);
    let p = &raw const m[&1];
    assert!(unsafe { *p } == x);
}
