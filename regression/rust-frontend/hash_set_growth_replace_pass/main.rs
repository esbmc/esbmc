use std::collections::HashSet;


// `replace` makes room only for a new element.
fn main() {
    let mut s = HashSet::from([5u64, 6, 7]);
    let p: *const u64 = s.get(&5).unwrap();
    s.replace(6);
    assert!(unsafe { *p } == 5);
}
