use std::collections::HashSet;

// esbmc-oracle: random hasher
fn main() {
    let mut s = HashSet::from([1u64, 3]);
    let p: *const u64 = s.get(&3).unwrap();
    s.remove(&1);
    s.insert(2);
    assert!(unsafe { *p } == 3);
    assert!(s.contains(&2) && !s.contains(&1) && s.len() == 2);
}
