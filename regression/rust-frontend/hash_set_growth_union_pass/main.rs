use std::collections::HashSet;


// The union has room for seven elements.
fn main() {
    let mut s = &HashSet::from([1u64, 2]) | &HashSet::from([3, 4]);
    let p: *const u64 = s.get(&4).unwrap();
    s.reserve(3);
    assert!(unsafe { *p } == 4);
}
