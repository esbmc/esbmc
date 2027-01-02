use std::collections::HashSet;

fn main() {
    let s: HashSet<u8> = HashSet::with_capacity(4);
    assert!(s.capacity() >= 4);
}
