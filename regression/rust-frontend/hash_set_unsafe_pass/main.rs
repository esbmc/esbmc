use std::collections::HashSet;

fn main() {
    let a = HashSet::from([1u8, 2]);
    let p = &a as *const HashSet<u8>;
    let b = HashSet::from([2u8]);
    assert!(unsafe { &*p }.difference(&b).next() == Some(&1));
    assert!(a.len() == 2);
}
