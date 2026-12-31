use std::collections::BTreeMap;

fn main() {
    let mut m = BTreeMap::from([(1u8, 7u8), (2, 3)]);
    m.retain(|k, _| *k != 2);
    assert!(m.contains_key(&2));
}
