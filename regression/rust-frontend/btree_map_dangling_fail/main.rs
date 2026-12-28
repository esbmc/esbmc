use std::collections::BTreeMap;

fn main() {
    let mut m = BTreeMap::new();
    m.insert(1u8, 7u8);
    let p = &raw const m[&1];
    drop(m);
    let _x = unsafe { *p };
}
