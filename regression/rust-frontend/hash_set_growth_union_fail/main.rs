use std::collections::HashSet;


fn main() {
    let mut s = &HashSet::from([1u64, 2]) | &HashSet::from([3, 4]);
    let p: *const u64 = s.get(&4).unwrap();
    s.reserve(4);
    assert!(unsafe { *p } == 4);
}
