use std::collections::HashSet;

fn main() {
    let (x, y) = (1u8, 1u8);
    let a = HashSet::from([&x]);
    let b = HashSet::from([&y, &2]);
    let both = &a | &b;
    assert!(std::ptr::eq(*both.get(&1).unwrap(), &x));
}
