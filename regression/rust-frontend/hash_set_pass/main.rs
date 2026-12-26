use std::collections::HashSet;

fn main() {
    let (x, y) = (esbmc::any_u8(), esbmc::any_u8());
    let mut s = HashSet::new();
    assert!(s.is_empty() && s.insert(x));
    assert!(s.insert(y) == (x != y));
    assert!(s.contains(&x) && s.contains(&y));
    assert!(s.len() == if x == y { 1 } else { 2 });
    assert!(s.remove(&x) && !s.remove(&x));
    assert!(s.contains(&y) == (x != y));
}
