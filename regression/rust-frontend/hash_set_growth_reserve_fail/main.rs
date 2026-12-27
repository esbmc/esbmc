use std::collections::HashSet;

fn main() {
    let mut s = HashSet::from([5u64]);
    let p: *const u64 = s.get(&5).unwrap();
    if esbmc::any_bool() {
        s.reserve(3);
    }
    assert!(unsafe { *p } == 5);
}
