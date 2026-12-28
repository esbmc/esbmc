use std::collections::BTreeSet;

fn main() {
    let mut s = BTreeSet::new();
    s.insert(3u8);
    assert!(s.insert(3));
}
