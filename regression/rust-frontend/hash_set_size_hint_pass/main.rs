use std::collections::HashSet;

fn main() {
    let a = HashSet::from([1u8, 2]);
    let b = HashSet::from([2u8, 3, 4]);
    let mut union = a.union(&b);
    assert!(union.size_hint() == (3, Some(5)));
    union.next();
    assert!(union.size_hint() == (2, Some(4)));
    let mut only = a.difference(&b);
    assert!(only.size_hint() == (0, Some(2)));
    let first = a.iter().next() == Some(&1);
    only.next();
    assert!(only.size_hint() == (0, Some(usize::from(first))));
    assert!(a.intersection(&b).size_hint() == (0, Some(2)));
    assert!(b.intersection(&a).size_hint() == (0, Some(2)));
    assert!(a.symmetric_difference(&b).size_hint() == (0, Some(5)));
}
