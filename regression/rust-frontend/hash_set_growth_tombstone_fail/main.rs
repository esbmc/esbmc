use std::collections::HashSet;


// The one removed was among 16, which may be next to each other. Its bucket then
// counts as used.
fn main() {
    let mut s = HashSet::with_capacity(15);
    for i in 0u64..16 {
        s.insert(i);
    }
    let p: *const u64 = s.get(&0).unwrap();
    s.remove(&1);
    s.reserve(13);
    let v = unsafe { *p };
    std::mem::forget(s);
    assert!(v == 0);
}
