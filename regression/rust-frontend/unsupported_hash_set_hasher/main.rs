use std::collections::HashSet;
use std::hash::{BuildHasherDefault, DefaultHasher};

fn main() {
    let mut s: HashSet<u8, BuildHasherDefault<DefaultHasher>> = HashSet::default();
    assert!(s.insert(1));
}
