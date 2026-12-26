use std::collections::HashSet;

fn main() {
    let (x, y) = (esbmc::any_u8(), esbmc::any_u8());
    let mut s = HashSet::new();
    s.insert(x);
    s.insert(y);
    assert!(s.len() == 2);
}
