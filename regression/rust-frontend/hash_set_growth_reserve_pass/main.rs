use std::collections::HashSet;

// The table has room for two more elements.
fn main() {
    let mut s = HashSet::from([5u64]);
    let p: *const u64 = s.get(&5).unwrap();
    if esbmc::any_bool() {
        s.reserve(2);
    }
    assert!(unsafe { *p } == 5);
}
