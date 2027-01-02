use std::collections::HashSet;

fn main() {
    let x = esbmc::any_u8();
    let mut s = HashSet::with_capacity(2);
    s.extend([1u8]);
    s.extend(&[x]);
    s.retain(|k| *k != 2);
    assert!(s.contains(&1) && s.get(&x).is_some() == (x != 2));
}
