use std::collections::HashSet;

fn main() {
    let (x, y) = (1u8, 1u8);
    let a = HashSet::from([&x]);
    let b = HashSet::from([&y, &2]);
    let from_b = [&a | &b, &b | &a];
    assert!(from_b
        .iter()
        .all(|s| std::ptr::eq(s.get(&1).copied().unwrap(), &y)));
    let from_a = [&a & &b, &b & &a];
    assert!(from_a
        .iter()
        .all(|s| std::ptr::eq(s.get(&1).copied().unwrap(), &x)));
}
