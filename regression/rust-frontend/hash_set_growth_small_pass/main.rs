use std::collections::HashSet;

// The smallest table for elements of two bytes has room for seven if hashbrown
// compares 16 buckets at once, as with SSE2, and for three if it compares 8.
const ROOM: u16 = if cfg!(target_feature = "sse2") { 7 } else { 3 };

fn main() {
    let mut s = HashSet::from([0u16]);
    let p: *const u16 = s.get(&0).unwrap();
    for i in 1..ROOM {
        s.insert(i);
    }
    assert!(unsafe { *p } == 0);
}
