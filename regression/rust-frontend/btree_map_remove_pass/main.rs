use std::collections::BTreeMap;

fn main() {
    let mut m = BTreeMap::new();
    for k in 0..12u8 {
        m.insert(k, Box::new(k));
    }
    // Merges the two leaves again.
    for k in 0..12u8 {
        assert!(*m.remove(&k).unwrap() == k);
        assert!(m.remove(&k).is_none());
    }
    assert!(m.is_empty());
}
