use std::collections::HashSet;

// esbmc-oracle: random hasher
fn main() {
    let mut s = HashSet::from([1u64]);
    let p: *const u64 = s.get(&1).unwrap();
    s.remove(&1);
    s.insert(2);
    assert!(unsafe { *p } != 2);
}
