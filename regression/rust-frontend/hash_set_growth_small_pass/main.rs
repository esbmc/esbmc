use std::collections::HashSet;


// The smallest table for elements of two bytes has room for seven.
fn main() {
    let mut s = HashSet::from([0u16]);
    let p: *const u16 = s.get(&0).unwrap();
    for i in 1..7 {
        s.insert(i);
    }
    assert!(unsafe { *p } == 0);
}
