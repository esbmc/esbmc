use std::collections::BTreeMap;

fn main() {
    let mut m = BTreeMap::new();
    assert!(m.insert(3u8, 1u8).is_none());
    // Goes before the first entry, which is moved.
    assert!(m.insert(1, 2).is_none());
    assert!(m.insert(3, 5) == Some(1));
    assert!(m.len() == 2);
    assert!(m.first_key_value() == Some((&1, &2)));
    assert!(m.last_key_value() == Some((&3, &5)));
}
