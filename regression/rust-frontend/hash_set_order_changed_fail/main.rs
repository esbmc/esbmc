use std::collections::HashSet;

fn main() {
    let mut s = HashSet::from([1u8, 2]);
    let first = *s.iter().next().unwrap();
    s.reserve(100);
    assert!(s.iter().next() == Some(&first));
}
