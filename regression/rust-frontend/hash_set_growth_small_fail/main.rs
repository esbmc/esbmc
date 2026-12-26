use std::collections::HashSet;


fn main() {
    let mut s = HashSet::from([0u16]);
    let p: *const u16 = s.get(&0).unwrap();
    for i in 1..8 {
        s.insert(i);
    }
    assert!(unsafe { *p } == 0);
}
