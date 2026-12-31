use std::collections::HashSet;

fn main() {
    let s = HashSet::from([1u8, 2]);
    assert!(s.iter().next() == Some(&1));
}
