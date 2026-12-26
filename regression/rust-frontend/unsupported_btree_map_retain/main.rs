use std::collections::BTreeMap;

fn main() {
    let mut m = BTreeMap::from([(1u8, 7u8)]);
    m.retain(|k, _| *k != 1);
    assert!(m.is_empty());
}
