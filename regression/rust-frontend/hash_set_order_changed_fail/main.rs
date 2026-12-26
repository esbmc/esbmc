use std::collections::HashSet;

fn main() {
    let mut s = HashSet::from([1u8, 2, 3]);
    let first = *s.iter().next().unwrap();
    s.insert(4);
    assert!(s.iter().next() == Some(&first) || s.iter().next() == Some(&4));
}
