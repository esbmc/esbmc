use std::collections::HashSet;

fn main() {
    let a = HashSet::from([1u8, 2]);
    let b = HashSet::from([2u8, 3]);
    let mut only = a.difference(&b);
    only.next();
    assert!(only.size_hint() == (0, Some(1)));
}
