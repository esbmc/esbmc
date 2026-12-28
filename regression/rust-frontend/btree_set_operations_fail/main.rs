use std::collections::BTreeSet;

fn main() {
    let a = BTreeSet::from([1u8, 2]);
    let b = BTreeSet::from([2u8, 3]);
    assert!(a.difference(&b).next() == Some(&2));
}
