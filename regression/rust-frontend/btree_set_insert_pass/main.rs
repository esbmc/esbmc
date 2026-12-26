use std::collections::BTreeSet;

fn main() {
    let mut s = BTreeSet::new();
    assert!(s.is_empty() && !s.contains(&3));
    assert!(s.insert(3u8));
    assert!(!s.insert(3u8));
    assert!(s.contains(&3) && s.len() == 1);
}
