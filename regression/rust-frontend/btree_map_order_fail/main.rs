use std::collections::BTreeMap;

fn main() {
    let mut m = BTreeMap::new();
    m.insert(3u8, 1u8);
    m.insert(1, 2);
    assert!(m.first_key_value() == Some((&3, &1)));
}
