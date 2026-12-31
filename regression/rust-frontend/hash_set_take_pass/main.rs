use std::collections::HashSet;

fn main() {
    let x = esbmc::any_u8();
    let mut s = HashSet::from([1u8, x]);
    assert!(s.take(&1) == Some(1) && s.take(&1).is_none());
    assert!(s.len() == usize::from(x != 1));
}
