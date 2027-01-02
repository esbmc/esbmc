use std::collections::HashSet;

fn main() {
    let mut s = HashSet::from([5u8]);
    let p: *const u8 = s.get(&5).unwrap();
    s.remove(&5);
    drop(s);
    assert!(unsafe { *p } == 5);
}
