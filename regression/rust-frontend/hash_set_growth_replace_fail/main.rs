use std::collections::HashSet;


fn main() {
    let mut s = HashSet::from([5u64, 6, 7]);
    let p: *const u64 = s.get(&5).unwrap();
    s.replace(8);
    assert!(unsafe { *p } == 5);
}
