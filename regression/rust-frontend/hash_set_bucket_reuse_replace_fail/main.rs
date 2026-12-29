use std::collections::HashSet;

// esbmc-oracle: random hasher
fn main() {
    let mut s = HashSet::from([1u64]);
    let p: *const u64 = s.get(&1).unwrap();
    s.take(&1);
    s.replace(2);
    assert!(unsafe { *p } != 2);
}
