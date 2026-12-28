use std::collections::HashSet;
use std::hash::{BuildHasherDefault, DefaultHasher};

fn main() {
    let k = esbmc::any_u8();
    let mut s: HashSet<u8, BuildHasherDefault<DefaultHasher>> = HashSet::default();
    assert!(s.insert(1));
    assert!(s.insert(k) == (k != 1));
}
