use std::collections::HashSet;


// The table has room for 28 elements. The one removed was among 15, too few for
// all of the 16 buckets that hashbrown compares at once.
fn main() {
    let mut s = HashSet::with_capacity(15);
    for i in 0u64..15 {
        s.insert(i);
    }
    let p: *const u64 = s.get(&0).unwrap();
    s.remove(&1);
    s.reserve(14);
    assert!(unsafe { *p } == 0);
}
