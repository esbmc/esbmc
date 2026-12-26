use std::collections::HashSet;

fn main() {
    let a = HashSet::from([Box::new(1u8)]);
    let b = HashSet::from([Box::new(2)]);
    assert!(a.union(&b).count() == 2);
    assert!((&a - &b).len() == 1);
    assert!(b.into_iter().next().is_some());
}
