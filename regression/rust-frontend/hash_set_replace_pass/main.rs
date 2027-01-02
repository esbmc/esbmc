use std::collections::HashSet;

fn main() {
    let (old, new) = (1u8, 1u8);
    let mut s = HashSet::from([&old]);
    assert!(!s.insert(&new));
    assert!(std::ptr::eq(*s.get(&1).unwrap(), &old));
    assert!(std::ptr::eq(s.replace(&new).unwrap(), &old));
    assert!(s.len() == 1 && std::ptr::eq(*s.get(&1).unwrap(), &new));
    assert!(s.replace(&2).is_none() && s.len() == 2);
}
