use std::collections::HashSet;

// The table has room for 28 elements. The one removed was among too few for all of
// the buckets that hashbrown compares at once: 16 with SSE2, else 8.
const FEW: usize = if cfg!(target_feature = "sse2") { 15 } else { 7 };

fn main() {
    let mut s = HashSet::with_capacity(15);
    for i in 0..FEW as u64 {
        s.insert(i);
    }
    let p: *const u64 = s.get(&0).unwrap();
    s.remove(&1);
    s.reserve(29 - FEW);
    assert!(unsafe { *p } == 0);
}
