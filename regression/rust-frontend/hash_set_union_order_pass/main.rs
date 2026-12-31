use std::collections::HashSet;

fn main() {
    let a = HashSet::from([1u8]);
    let b = HashSet::from([2u8, 3]);
    assert!(a.union(&b).last() == Some(&1));
    let shared = [HashSet::from([4u8, 5]), HashSet::from([5, 4])];
    let [c, d] = &shared;
    assert!(c.intersection(d).next() == c.iter().next());
}
