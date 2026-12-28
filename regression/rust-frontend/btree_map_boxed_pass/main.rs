use std::collections::BTreeMap;

fn main() {
    let mut m = BTreeMap::new();
    m.insert(1u8, Box::new(7u8));
    assert!(*m[&1] == 7);
}
