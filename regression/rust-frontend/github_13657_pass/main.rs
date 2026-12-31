use std::collections::BTreeSet;

fn main() {
    let mut s: BTreeSet<u8> = BTreeSet::new();
    // The twelfth key splits the leaf.
    for i in 0..12 {
        s.insert(i);
    }
    assert!(s.range(5..).next() == Some(&5));
}
