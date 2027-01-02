use std::collections::HashSet;

fn main() {
    let mut s = HashSet::from([esbmc::any_u8()]);
    let copy = s.clone();
    assert!(copy == s);
    assert!(s.drain().all(|k| copy.contains(&k)));
    assert!(s.is_empty() && s != copy);
    s.reserve(1);
    s.insert(7);
    s.shrink_to_fit();
    s.clear();
    assert!(s == HashSet::default());
}
