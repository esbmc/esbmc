use std::collections::BTreeSet;

fn main() {
    let a = BTreeSet::from([1u8]);
    let b = BTreeSet::from([2u8]);
    assert!(a.union(&b).count() == 2);
}
