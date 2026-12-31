use std::collections::HashSet;

fn main() {
    let (old, new) = (1u8, 1u8);
    let mut s = HashSet::from([&old]);
    s.insert(&new);
    assert!(std::ptr::eq(*s.get(&1).unwrap(), &new));
}
