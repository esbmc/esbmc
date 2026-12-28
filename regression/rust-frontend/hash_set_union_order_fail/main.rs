use std::collections::HashSet;

fn main() {
    let a = HashSet::from([1u8]);
    let b = HashSet::from([2u8, 3]);
    assert!(a.union(&b).next() == Some(&2));
}
